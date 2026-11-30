"""Finite original-shape direct-primitives timing, never whole training speed."""
from pathlib import Path
import argparse,ctypes as C,hashlib,importlib.util,json,math,os,statistics,time
import numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
def verify(package):
 for name,h in json.loads((package/'deployment.json').read_text())['files'].items():assert sha(package/name)==h,name
 plan=json.loads((package/'plan.json').read_text());assert plan['cases']==10 and plan['retained_pairs']==6 and plan['calls_per_block']==8
 assert not plan['whole_step_speed_measurement'] and plan['numerical_qualification_job']==178997
 assert plan['allocator_cap_GiB']==8 and plan['required_free_GiB']==16
 assert [(s['width'],s['batch']) for s in plan['shapes']]==[(128,81920),(512,81920),(640,49152),(2560,49152),(640,40960),(2560,40960),(1536,16384),(6144,16384),(1536,40960),(6144,40960)]
 return plan
def bindings(package):
 spec=importlib.util.spec_from_file_location('qualified_nm_dac_probe',package/'numeric_probe.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
 torch,native,fused,path=base.bindings(package)
 ref=C.CDLL(str(package/'libsout_initial_nm_dac_reference_v1.so'))
 ref.sout_nm_dac_reference_create_v1.argtypes=[C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t]+[C.c_void_p]*5
 ref.sout_nm_dac_reference_create_v1.restype=C.c_void_p
 ref.sout_nm_dac_reference_run_v1.argtypes=[C.c_void_p,C.c_int]+[C.c_void_p]*6+[C.c_float]*3+[C.c_uint,C.c_void_p]
 ref.sout_nm_dac_reference_run_v1.restype=C.c_int
 ref.sout_nm_dac_reference_counts_v1.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.c_size_t];ref.sout_nm_dac_reference_counts_v1.restype=C.c_int
 ref.sout_nm_dac_reference_destroy_v1.argtypes=[C.c_void_p];ref.sout_nm_dac_reference_destroy_v1.restype=None
 functions=[C.cast(fn,C.c_void_p) for fn in [fused.sout_initial_nm_dac_validate_v1,fused.sout_initial_nm_dac_fused_v1,native.sout_prepared_head_max_probe_v14,native.sout_vector_input_native_probe]]
 return torch,native,fused,path,ref,functions,base.View
def cpu(package,output):
 plan=verify(package);torch,native,fused,path,ref,functions,View=bindings(package)
 assert not torch.cuda.is_initialized()
 rejects=0;contexts=0
 fake=[(i+1)*2**40 for i in range(6)]
 for shape in plan['shapes']:
  width,batch=shape['width'],shape['batch']
  ctx=ref.sout_nm_dac_reference_create_v1(width,batch,2**48,4096,2**49,*functions);assert ctx;contexts+=1
  counts=(C.c_uint64*2)();assert ref.sout_nm_dac_reference_counts_v1(ctx,counts,2)==0 and list(counts)==[0,0]
  # Both actual C branches reject before any CUDA call; no fake arithmetic.
  for mode in [0,1]:
   for pointers,options in [(fake,1),([0]+fake[1:],0),([fake[5]]+fake[1:],0)]:
    assert ref.sout_nm_dac_reference_run_v1(ctx,mode,*pointers,1.,2./65535,0.,options,None)==1;rejects+=1
  for mode in [-1,2]:
   assert ref.sout_nm_dac_reference_run_v1(ctx,mode,*fake,1.,2./65535,0.,0,None)==1;rejects+=1
  assert ref.sout_nm_dac_reference_counts_v1(ctx,counts,2)==0 and list(counts)==[0,0]
  ref.sout_nm_dac_reference_destroy_v1(ctx)
 create_args=[640,49152,2**48,4096,2**49,*functions]
 for index,values in [(0,[0,3,641,16385]),(1,[0,1,2**31]),(2,[0]),(3,[0]),(4,[0,2**49+1]),(5,[0]),(6,[0]),(7,[0]),(8,[0])]:
  for value in values:
   args=create_args.copy();args[index]=value;assert not ref.sout_nm_dac_reference_create_v1(*args);rejects+=1
 assert not torch.cuda.is_initialized()
 write(output,dict(passed=True,cases=10,actual_contexts_created_destroyed=contexts,invalid_actual_CAPI_calls_rejected=rejects,
  both_actual_C_branches_checked_before_CUDA=True,manifest_sha256=sha(package/'deployment.json'),native_sha256=sha(path),
  CUDA_context_created=False,GPU_executed=False,speed_verified=False))
def digest(array):return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()
def fixture(width,batch,seed):
 x=np.random.default_rng(seed).standard_normal((batch,width),dtype=np.float32)
 x[0]=0.;x[1]=-0.;u=x.view('uint32');u[2,0]=0x7fc01234;u[3,-1]=0xffc05678
 u[4,:]=np.resize(np.array([1,0x80000001,0x7fffff,0x807fffff],dtype='uint32'),width)
 u[5,:4]=[0x7f800000,0xff800000,0x7fc01234,0xffc05678]
 return x
def gpu(package,output):
 plan=verify(package);torch,native,fused,path,ref,functions,View=bindings(package)
 admission=Path(os.environ['SOUT_NM_DAC_TIMING_CPU_PATH']);assert sha(admission)==os.environ['SOUT_NM_DAC_TIMING_CPU_SHA256']
 a=json.loads(admission.read_text());assert a['passed'] and a['manifest_sha256']==sha(package/'deployment.json') and not a['CUDA_context_created']
 assert not torch.cuda.is_initialized() and os.environ['SLURM_JOB_ID'].isdigit()
 assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(10,3)
 props=torch.cuda.get_device_properties(0);assert props.multi_processor_count==148
 free,total=torch.cuda.mem_get_info();assert free>plan['required_free_GiB']*2**30
 torch.cuda.set_per_process_memory_fraction(plan['allocator_cap_GiB']*2**30/total);torch.manual_seed(1337)
 stream=torch.cuda.current_stream().cuda_stream
 output.mkdir(parents=True,exist_ok=False)
 result=dict(job=int(os.environ['SLURM_JOB_ID']),complete=False,passed=False,cases=[],manifest_sha256=sha(package/'deployment.json'),
  actual_G3_CPU_admission_sha256=sha(admission),native_sha256=sha(path),driver_sha256=sha(package/'timing.py'),
  direct_primitives_reference_only=True,native_caller_integration=False,native_caller_curand_allocation_qualified=False,
  whole_step_speed_verified=False,full_cost_training_qualified=False,raw_full_outputs_retained=False,
  all_output_elements_CPU_bit_compared_with_SHA_and_saved_windows=True,setup_cleanup_amortized_in_blocks=False)
 def save():write(output/'results.json',result)
 save()
 def call(ctx,mode,arrays,x):
  assert ref.sout_nm_dac_reference_run_v1(ctx,mode,*[t.data_ptr() for t in arrays],x.data_ptr(),1.,2./65535,0.,0,stream)==0
 def check(arrays,name,ordinal):
  fields=['output','nm_scales','input_scales','exceeded','any_exceeded'];rows=[];windows={}
  for field,ta,tb in zip(fields,arrays[0],arrays[1]):
   av,bv=ta.cpu().numpy(),tb.cpu().numpy();different=int(np.count_nonzero(av.view('uint32')!=bv.view('uint32')))
   ah,bh=digest(av),digest(bv);assert different==0 and ah==bh,(name,ordinal,field,different)
   if field in ['exceeded','any_exceeded']:assert not np.any(av)
   if av.ndim==2:
    ids=np.unique(np.array([0,1,2,3,4,5,av.shape[0]//2,av.shape[0]-1]))
    cols=np.unique(np.array([0,1,2,3,av.shape[1]//2,av.shape[1]-1]))
    window=av[np.ix_(ids,cols)].copy();windows['row_indices']=ids;windows['column_indices']=cols
   else:window=av.copy()
   windows['native_'+field]=window;windows['fused_'+field]=bv[np.ix_(ids,cols)].copy() if av.ndim==2 else bv.copy()
   rows.append(dict(field=field,shape=list(av.shape),dtype=av.dtype.name,bytes=av.nbytes,native_SHA256=ah,fused_SHA256=bh,bit_different_values=different))
  # Audit the native scale-copy relation separately, not just equality of arms.
  assert torch.equal(arrays[0][1].view(torch.int32),arrays[0][2].view(torch.int32))
  target=output/f'{name}-check{ordinal}.npz';np.savez_compressed(target,**windows)
  return dict(fields=rows,windows_file=target.name,windows_sha256=sha(target),native_scale_copy_bits_exact=True)
 for index,shape in enumerate(plan['shapes']):
  setup=time.monotonic();width,batch=shape['width'],shape['batch'];name=shape['name']
  host=fixture(width,batch,1337+index);input_SHA=digest(host);x=torch.from_numpy(host).cuda();del host
  offsets=(torch.arange(batch+1,dtype=torch.int64)*width).cuda()
  def arrays():return [torch.empty_like(x),torch.empty(batch,device='cuda'),torch.empty(batch,device='cuda'),torch.empty(batch,dtype=torch.int32,device='cuda'),torch.empty(1,dtype=torch.int32,device='cuda')]
  buffers=[arrays(),arrays()];view=View(None,None,None,None,width,batch,1);needed=C.c_size_t(0)
  assert native.sout_prepared_head_max_probe_v14(None,C.byref(needed),0,x.data_ptr(),C.byref(view),buffers[0][1].data_ptr(),offsets.data_ptr(),stream)==0
  scratch=torch.empty(max(needed.value,1),dtype=torch.uint8,device='cuda')
  ctx=ref.sout_nm_dac_reference_create_v1(width,batch,scratch.data_ptr(),needed.value,offsets.data_ptr(),*functions);assert ctx
  torch.cuda.synchronize();setup_seconds=time.monotonic()-setup
  cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
  row=dict(**shape,setup_seconds=setup_seconds,checks=[],blocks=[],expected_calls_per_arm=51,passed=False)
  try:
   for mode in [0,1]:call(ctx,mode,buffers[mode],x)
   row['checks'].append(check(buffers,name,0))
   for warm in range(2):
    for mode in [0,1]:call(ctx,mode,buffers[mode],x)
   torch.cuda.synchronize()
   for pair in range(6):
    order=[0,1] if pair%2==0 else [1,0]
    for mode in order:
     start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     torch.cuda.synchronize();wall=time.monotonic();start.record()
     for call_index in range(8):call(ctx,mode,buffers[mode],x)
     end.record();end.synchronize();elapsed=time.monotonic()-wall
     row['blocks'].append(dict(pair=pair,mode=mode,calls=8,CUDA_event_ms=start.elapsed_time(end),wall_seconds_including_event_sync=elapsed))
    row['checks'].append(check(buffers,name,pair+1))
   counts=(C.c_uint64*2)();assert ref.sout_nm_dac_reference_counts_v1(ctx,counts,2)==0 and list(counts)==[51,51]
   row['successful_CAPI_calls_by_arm']=list(counts)
   row['input_before_SHA256']=input_SHA;row['input_after_SHA256']=digest(x.cpu().numpy());assert input_SHA==row['input_after_SHA256']
   row['torch_CPU_and_CUDA_RNG_unchanged']=torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state());assert row['torch_CPU_and_CUDA_RNG_unchanged']
   row['median_ms_per_call']={str(mode):statistics.median(b['CUDA_event_ms']/8 for b in row['blocks'] if b['mode']==mode) for mode in [0,1]}
   row['median_wall_ms_per_call']={str(mode):statistics.median(b['wall_seconds_including_event_sync']*1000/8 for b in row['blocks'] if b['mode']==mode) for mode in [0,1]}
   row['fused_over_reference_CUDA_ratio']=row['median_ms_per_call']['1']/row['median_ms_per_call']['0']
   row['passed']=True
  finally:
   torch.cuda.synchronize();begin=time.monotonic();ref.sout_nm_dac_reference_destroy_v1(ctx)
   del x,offsets,scratch,buffers;torch.cuda.empty_cache();row['cleanup_seconds']=time.monotonic()-begin
   result['cases'].append(row);save()
  assert row['passed']
 result.update(complete=True,passed=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
 save()
def audit(package,folder,output):
 plan=verify(package);r=json.loads((folder/'results.json').read_text());assert r['complete'] and r['passed'] and len(r['cases'])==10
 assert r['manifest_sha256']==sha(package/'deployment.json') and r['driver_sha256']==sha(package/'timing.py')
 assert r['direct_primitives_reference_only'] and not r['whole_step_speed_verified'] and not r['raw_full_outputs_retained']
 raw={'results.json':sha(folder/'results.json')};times=[]
 for row,shape in zip(r['cases'],plan['shapes']):
  assert all(row[k]==v for k,v in shape.items()) and row['passed'] and row['successful_CAPI_calls_by_arm']==[51,51]
  assert row['torch_CPU_and_CUDA_RNG_unchanged'] and row['input_before_SHA256']==row['input_after_SHA256'] and len(row['input_before_SHA256'])==64
  assert len(row['blocks'])==12 and len(row['checks'])==7
  for pair in range(6):
   blocks=row['blocks'][2*pair:2*pair+2];assert [b['mode'] for b in blocks]==([0,1] if pair%2==0 else [1,0])
   for b in blocks:assert b['pair']==pair and b['calls']==8 and math.isfinite(b['CUDA_event_ms']) and b['CUDA_event_ms']>0 and b['wall_seconds_including_event_sync']>0
  for check in row['checks']:
   assert check['native_scale_copy_bits_exact'];path=folder/check['windows_file'];assert sha(path)==check['windows_sha256'];raw[path.name]=sha(path)
   with np.load(path,allow_pickle=False) as windows:
    ids=np.unique(np.array([0,1,2,3,4,5,row['batch']//2,row['batch']-1]));cols=np.unique(np.array([0,1,2,3,row['width']//2,row['width']-1]))
    assert np.array_equal(windows['row_indices'],ids) and np.array_equal(windows['column_indices'],cols)
    for field in ['output','nm_scales','input_scales','exceeded','any_exceeded']:
     x,y=windows['native_'+field],windows['fused_'+field];assert x.dtype==y.dtype and x.shape==y.shape and np.array_equal(x.view('uint32'),y.view('uint32'))
     assert x.shape==((len(ids),len(cols)) if field=='output' else ((1,) if field=='any_exceeded' else (row['batch'],)))
     assert x.dtype.name==('int32' if field in ['exceeded','any_exceeded'] else 'float32')
    assert not np.any(windows['native_exceeded']) and not np.any(windows['native_any_exceeded'])
    assert np.array_equal(windows['native_nm_scales'].view('uint32'),windows['native_input_scales'].view('uint32'))
   fields=check['fields'];assert [f['field'] for f in fields]==['output','nm_scales','input_scales','exceeded','any_exceeded']
   for f,expected_shape,dtype in zip(fields,[[row['batch'],row['width']],[row['batch']],[row['batch']],[row['batch']],[1]],['float32','float32','float32','int32','int32']):
    assert f['shape']==expected_shape and f['dtype']==dtype and f['bytes']==math.prod(expected_shape)*4
    assert f['native_SHA256']==f['fused_SHA256'] and len(f['native_SHA256'])==64 and f['bit_different_values']==0
  medians={str(mode):statistics.median(b['CUDA_event_ms']/8 for b in row['blocks'] if b['mode']==mode) for mode in [0,1]}
  assert medians==row['median_ms_per_call'];ratio=medians['1']/medians['0'];assert ratio==row['fused_over_reference_CUDA_ratio']
  wall={str(mode):statistics.median(b['wall_seconds_including_event_sync']*1000/8 for b in row['blocks'] if b['mode']==mode) for mode in [0,1]}
  assert wall==row['median_wall_ms_per_call']
  times.append(dict(**shape,reference_ms=medians['0'],fused_ms=medians['1'],fused_over_reference_ratio=ratio,
   reference_wall_ms=wall['0'],fused_wall_ms=wall['1'],setup_seconds=row['setup_seconds'],cleanup_seconds=row['cleanup_seconds']))
 write(output,dict(passed=True,job=r['job'],cases=10,retained_pairs_per_case=6,successful_calls_per_arm_per_case=51,raw_sha256=raw,
  manifest_sha256=r['manifest_sha256'],timings=times,component_measurement_only=True,
  full_output_bit_comparisons_and_SHA_recorded_by_pinned_GPU_runner=True,independent_full_output_array_reaudit=False,
  saved_windows_independently_audited=True,setup_cleanup_reported_separately=True,
  native_caller_integration=False,whole_step_speed_verified=False,goal_complete=False))
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu','gpu','audit']);p.add_argument('--package',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--folder',type=Path)
 a=p.parse_args()
 if a.mode=='audit':audit(a.package,a.folder,a.output)
 else:globals()[a.mode](a.package,a.output)
if __name__=='__main__':main()
