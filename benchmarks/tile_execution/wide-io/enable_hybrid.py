"""Enable addressed embedding and late sparse BM retries for a study run."""

from pathlib import Path
import runpy
import sys

from aihwkit.simulator import rpu_base


def enable_sparse():
    binding = rpu_base.tiles.CudaAnalogTile
    read_many = binding.read_many

    def read(tiles, inputs, **options):
        if (
            options.get("backward") and not options.get("one_hot_ids")
            and inputs[0].shape[0] in (8192, 40960)
        ):
            options["sparse_backward_retry"] = True
        return read_many(tiles, inputs, **options)

    binding.read_many = staticmethod(read)


def main():
    enable_sparse()
    script = Path(__file__).with_name("addressed_embedding.py")
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
