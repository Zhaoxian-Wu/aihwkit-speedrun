"""Finite standalone numerical comparison; no training hook or speed claim."""
from pathlib import Path
import argparse, ctypes as C, hashlib, json, os, sys

WIDTHS = [4, 16, 128, 192, 256, 384, 512, 640, 896, 1152, 1536, 1728, 2048, 4096, 8192, 16384]
NATIVE_SHA = '1a00f12e0f68cca6a659a0d6e70e80316d95e74e6819798f22d2ad9583ce3475'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

class View(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in ['errors', 'scales', 'active', 'mapping']] + [(n, C.c_size_t) for n in ['width', 'batch', 'channels']]

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')

def verify(package):
    plan = json.loads((package / 'plan.json').read_text())
    for name, h in json.loads((package / 'deployment.json').read_text())['files'].items():
        assert sha(package / name) == h, name
    for name, h in plan['files'].items():
        assert sha(package / name) == h, name
    assert plan['cases'] == 64 and not plan['speed_measurement'] and not plan['training_integration']
    assert plan['native_sha256'] == NATIVE_SHA
    return plan

def fixture(width, pattern):
    import numpy as np
    x = np.random.default_rng(1337 + width * 4 + pattern).standard_normal((7, width)).astype('float32')
    if pattern == 1:
        # Independent rows isolate all-NaN, leading/trailing NaN, infinity,
        # signed zero, subnormal and distinct NaN payload ordering.
        u = x.view('uint32')
        u[0, :] = 0x7fc01234
        u[1, 0] = 0xffc05678
        u[2, -1] = 0x7fc00001
        u[3, :4] = [0x7f800000, 0xff800000, 0x7fc01234, 0xffc05678]
        u[4, :] = np.resize(np.array([0, 0x80000000], dtype='uint32'), width)
        u[5, :] = np.resize(np.array([1, 0x80000001, 0x7fffff, 0x807fffff], dtype='uint32'), width)
        u[6, :] = np.resize(np.array([0x7fc01234, 0xffc05678, 0x3f000000, 0xbf800000], dtype='uint32'), width)
    elif pattern == 2:
        x[:] = np.resize(np.array([-1, -.5, -.25, -0., 0., .25, .5, 1.], dtype='float32'), width)
        x[0, :] = 0.
        x[1, :] = -0.
    elif pattern == 3:
        x[:] = np.resize(np.array([-.9375, -.8125, -.6875, -.5625, -.0625, .0625, .5625, .6875, .8125, .9375], dtype='float32'), width)
        x[:, -1] = 1.
    return x, [1., .75, 3.5, .625][pattern], [2. / 65535, 0., -.1, .125][pattern], [0., -.3, .2, 1.][pattern]

def bindings(package):
    import torch
    # The direct C probes need only the exact shared image, not Python module
    # initialization or a shadow aihwkit package. Torch supplies its dependencies.
    native_path = package.parent / 'candidate-native-sm103-v17/rpu_base.cpython-310-x86_64-linux-gnu.so'
    assert sha(native_path) == NATIVE_SHA
    native = C.CDLL(str(native_path))
    lib = C.CDLL(str(package / 'libsout_initial_nm_dac_fused_v1.so'))
    args = [C.c_void_p] * 6 + [C.c_size_t] * 2 + [C.c_float] * 3 + [C.c_uint]
    lib.sout_initial_nm_dac_validate_v1.argtypes = args
    lib.sout_initial_nm_dac_validate_v1.restype = C.c_int
    lib.sout_initial_nm_dac_fused_v1.argtypes = args + [C.c_void_p]
    lib.sout_initial_nm_dac_fused_v1.restype = C.c_int
    lib.sout_initial_nm_dac_policy_v1.argtypes = [C.POINTER(C.c_int), C.c_size_t]
    lib.sout_initial_nm_dac_policy_v1.restype = C.c_int
    native.sout_prepared_head_max_probe_v14.argtypes = [C.c_void_p, C.POINTER(C.c_size_t), C.c_int, C.c_void_p, C.POINTER(View), C.c_void_p, C.c_void_p, C.c_void_p]
    native.sout_prepared_head_max_probe_v14.restype = C.c_int
    native.sout_vector_input_native_probe.argtypes = [C.c_void_p] * 5 + [C.c_size_t] * 2 + [C.c_float] * 3 + [C.c_int] * 4 + [C.POINTER(C.c_int), C.c_void_p]
    native.sout_vector_input_native_probe.restype = C.c_int
    values = (C.c_int * 4)()
    assert lib.sout_initial_nm_dac_policy_v1(values, 4) == 0 and list(values) == [200802, 256, 16, 44]
    return torch, native, lib, native_path

def cpu(package, output):
    plan = verify(package)
    torch, native, lib, path = bindings(package)
    assert not torch.cuda.is_initialized()
    pointers = [(i + 1) * 2 ** 40 for i in range(6)]
    positives = 0
    for width in WIDTHS:
        for pattern in range(4):
            x, bound, res, asym = fixture(width, pattern)
            assert x.shape == (7, width) and x.dtype.name == 'float32'
            assert lib.sout_initial_nm_dac_validate_v1(*pointers, width, 7, bound, res, asym, 0) == 1
            positives += 1
    assert not torch.cuda.is_initialized() and C.sizeof(View) == 56
    write(output, dict(passed=True, mode='actual_CPU_bindings_and_64_fixtures', cases=positives,
        manifest_sha256=sha(package / 'deployment.json'), native_path=str(path), native_sha256=sha(path),
        CUDA_context_created=False, GPU_numerical_qualified=False, speed_verified=False,
        plan_sha256=sha(package / 'plan.json')))

def gpu(package, output):
    import numpy as np
    plan = verify(package)
    cpu_path = Path(os.environ['SOUT_INITIAL_NM_DAC_CPU_PATH'])
    assert sha(cpu_path) == os.environ['SOUT_INITIAL_NM_DAC_CPU_SHA256']
    admission = json.loads(cpu_path.read_text())
    assert admission['passed'] and admission['cases'] == 64 and not admission['CUDA_context_created']
    assert admission['manifest_sha256'] == sha(package / 'deployment.json')
    torch, native, lib, native_path = bindings(package)
    assert os.environ.get('SLURM_JOB_ID', '').isdigit() and not torch.cuda.is_initialized()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (10, 3)
    prop = torch.cuda.get_device_properties(0)
    assert prop.multi_processor_count == 148
    torch.cuda.set_per_process_memory_fraction(4 * 2 ** 30 / prop.total_memory)
    torch.cuda.init()
    # Initialize both RNGs before snapshots. Neither deterministic direct entry
    # should consume them. Native caller-owned curand allocation is OUT OF SCOPE.
    torch.manual_seed(1337)
    stream = torch.cuda.current_stream().cuda_stream
    result = dict(complete=False, passed=False, cases=[], job=int(os.environ['SLURM_JOB_ID']),
        manifest_sha256=sha(package / 'deployment.json'), native_sha256=sha(native_path),
        actual_G3_CPU_admission_sha256=sha(cpu_path),
        driver_sha256=sha(Path(__file__)), standalone_component_only=True,
        native_caller_RNG_allocation_qualified=False, native_training_integration=False,
        component_speed_verified=False, whole_step_speed_verified=False)
    output.mkdir(exist_ok=False, parents=True)
    def save(): write(output / 'results.json', result)
    save()
    for width in WIDTHS:
        for pattern in range(4):
            name = f'w{width}-p{pattern}'
            host, bound, res, asym = fixture(width, pattern)
            x = torch.from_numpy(host.copy()).cuda()
            offsets = (torch.arange(8, dtype=torch.int64) * width).cuda()
            def arrays():
                return [torch.full_like(x, -31.), torch.full((7,), -32., device='cuda'),
                    torch.full((7,), -33., device='cuda'), torch.full((7,), 34, dtype=torch.int32, device='cuda'),
                    torch.full((1,), 35, dtype=torch.int32, device='cuda')]
            reference, fused = arrays(), arrays()
            view = View(None, None, None, None, width, 7, 1)
            needed = C.c_size_t(0)
            assert native.sout_prepared_head_max_probe_v14(None, C.byref(needed), 0, x.data_ptr(), C.byref(view), reference[1].data_ptr(), offsets.data_ptr(), stream) == 0
            scratch = torch.empty(max(needed.value, 1), dtype=torch.uint8, device='cuda')
            torch.cuda.synchronize()
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state().clone()
            # Reference is the ORIGINAL CUB and vector4 DAC probes. Initial
            # copy/reset semantics are explicit; this is not native caller timing.
            assert native.sout_prepared_head_max_probe_v14(scratch.data_ptr(), C.byref(needed), 0, x.data_ptr(), C.byref(view), reference[1].data_ptr(), offsets.data_ptr(), stream) == 0
            reference[2].copy_(reference[1]); reference[3].zero_(); reference[4].zero_()
            selected = C.c_int(-1)
            blocks = min((width * 7 + 511) // 512, 296)
            assert native.sout_vector_input_native_probe(reference[0].data_ptr(), x.data_ptr(), reference[2].data_ptr(), None, None,
                width, 7, bound, res, asym, 0, blocks, 512, 1, C.byref(selected), stream) == 0
            assert selected.value == 1
            assert lib.sout_initial_nm_dac_fused_v1(*[a.data_ptr() for a in fused], x.data_ptr(), width, 7, bound, res, asym, 0, stream) == 0
            torch.cuda.synchronize()
            rng_equal = torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
            raw = dict(input_before=host, input_after=x.cpu().numpy())
            fields = ['output', 'nm_scales', 'input_scales', 'exceeded', 'any_exceeded']
            mismatches = {}
            for field, a, b in zip(fields, reference, fused):
                av, bv = a.cpu().numpy(), b.cpu().numpy()
                raw['native_' + field], raw['fused_' + field] = av, bv
                mismatches[field] = int(np.count_nonzero(av.view('uint32') != bv.view('uint32')))
            mismatches['input'] = int(np.count_nonzero(raw['input_before'].view('uint32') != raw['input_after'].view('uint32')))
            path = output / (name + '.npz'); np.savez_compressed(path, **raw)
            passed = not any(mismatches.values()) and rng_equal
            result['cases'].append(dict(name=name, width=width, batch=7, pattern=pattern, bound=bound, resolution=res,
                asymmetry=asym, raw_file=path.name, raw_sha256=sha(path), mismatches=mismatches,
                selected_native_vector4=selected.value, torch_CPU_and_CUDA_RNG_unchanged=rng_equal, passed=passed))
            save()
            assert passed, (name, mismatches, rng_equal)
            del x, offsets, scratch, reference, fused, raw
    result.update(complete=True, passed=True, peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    save()

def audit(package, folder, output):
    import numpy as np
    verify(package)
    r = json.loads((folder / 'results.json').read_text())
    assert r['complete'] and r['passed'] and len(r['cases']) == 64
    assert r['manifest_sha256'] == sha(package / 'deployment.json') and r['native_sha256'] == NATIVE_SHA
    assert r['driver_sha256'] == sha(package / 'probe.py')
    expected = [(w, p) for w in WIDTHS for p in range(4)]
    for row, (width, pattern) in zip(r['cases'], expected):
        assert (row['width'], row['pattern'], row['batch']) == (width, pattern, 7)
        host, bound, res, asym = fixture(width, pattern)
        assert (row['bound'], row['resolution'], row['asymmetry']) == (bound, res, asym)
        path = folder / row['raw_file']; assert sha(path) == row['raw_sha256']
        with np.load(path, allow_pickle=False) as raw:
            assert set(raw.files) == {'input_before', 'input_after'} | {a + b for a in ['native_', 'fused_'] for b in ['output', 'nm_scales', 'input_scales', 'exceeded', 'any_exceeded']}
            def exact(a, b): assert a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a.view('uint32'), b.view('uint32'))
            exact(host, raw['input_before']); exact(host, raw['input_after'])
            for field, shape, dtype in [('output', (7, width), 'float32'), ('nm_scales', (7,), 'float32'), ('input_scales', (7,), 'float32'), ('exceeded', (7,), 'int32'), ('any_exceeded', (1,), 'int32')]:
                a, b = raw['native_' + field], raw['fused_' + field]
                assert a.shape == shape and a.dtype.name == dtype
                exact(a, b)
            exact(raw['native_nm_scales'], raw['native_input_scales'])
            assert not np.any(raw['native_exceeded']) and not np.any(raw['native_any_exceeded'])
        assert row['passed'] and row['torch_CPU_and_CUDA_RNG_unchanged'] and row['selected_native_vector4'] == 1 and not any(row['mismatches'].values())
    write(output, dict(passed=True, job=r['job'], cases=64, independently_checked_raw_files=64,
        total_input_elements=sum(7 * w for w, p in expected),
        results_sha256=sha(folder / 'results.json'), manifest_sha256=r['manifest_sha256'],
        raw_sha256={row['raw_file']: row['raw_sha256'] for row in r['cases']},
        original_CUB_and_native_vector4_reference=True, all_returned_bits_and_scales_flags_input_exact=True,
        standalone_component_only=True, native_caller_RNG_allocation_qualified=False,
        speed_verified=False, native_training_integration=False, goal_complete=False))

def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['cpu', 'gpu', 'audit'])
    p.add_argument('--package', type=Path, required=True); p.add_argument('--output', type=Path, required=True); p.add_argument('--folder', type=Path)
    a = p.parse_args()
    if a.mode == 'audit': audit(a.package, a.folder, a.output)
    else: globals()[a.mode](a.package, a.output)

if __name__ == '__main__': main()
