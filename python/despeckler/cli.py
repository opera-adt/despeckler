from collections.abc import Callable
from functools import reduce
from pathlib import Path

import click

from despeckler import BLOCK_SIZE, CLIP, SOLVERS, __version__
from despeckler.rio_tools import MANTISSA_BITS, MAX_PIXELS, despeckle_file


POSITIVE = click.FloatRange(min=0, min_open=True)
AT_LEAST_ONE = click.IntRange(min=1)
LINEAR_POWER = 'Input and output are backscatter in linear power.'


def run_method(method: str, options: dict) -> None:
    click.echo(despeckle_file(options.pop('input_file'), options.pop('output_file'), method, **options))


def option_group(*options: Callable) -> Callable:
    def apply(command: Callable) -> Callable:
        return reduce(lambda decorated, option: option(decorated), reversed(options), command)

    return apply


def tv_options(weight: float, units: str) -> Callable:
    return option_group(
        click.option(
            '--weight',
            default=weight,
            show_default=True,
            type=POSITIVE,
            help=f'Data-fidelity weight, in {units}. Smaller values smooth more.',
        ),
        click.option('--max_num_iter', default=100, show_default=True, type=int, help='Maximum TV sweeps per block.'),
        click.option(
            '--eps',
            default=1e-3,
            show_default=True,
            type=float,
            help=f'Stop a block when the RMS change of one sweep falls to this value, in {units}.',
        ),
        click.option('--isotropic/--anisotropic', default=True, show_default=True, help='Isotropic or anisotropic TV.'),
    )


FILE_OPTIONS = option_group(
    click.option('--input_file', required=True, help='Raster to despeckle: a path, a URL or anything rasterio opens.'),
    click.option(
        '--output_file',
        required=True,
        type=click.Path(dir_okay=False, path_type=Path),
        help='Cloud-optimized GeoTIFF to write: float32 on the grid of input_file, NaN for nodata.',
    ),
    click.option(
        '--band',
        default=1,
        show_default=True,
        type=AT_LEAST_ONE,
        help='Band of input_file to despeckle. Its nodata value and mask are read as NaN.',
    ),
    click.option(
        '--max_pixels',
        default=MAX_PIXELS,
        show_default=True,
        type=AT_LEAST_ONE,
        help='Pixels read at once. A larger band is solved in strips of rows, with the same result.',
    ),
    click.option(
        '--mantissa_bits',
        default=MANTISSA_BITS,
        show_default=True,
        type=click.IntRange(1, 23),
        help='Mantissa bits of float32 kept in the output, for compression. 23 is lossless.',
    ),
)

LOOKS_OPTION = click.option(
    '--looks',
    default=None,
    show_default='measured on the central 4096 x 4096 pixels',
    type=POSITIVE,
    help='Equivalent number of looks of the input.',
)

CLIP_OPTION = click.option(
    '--clip',
    nargs=2,
    default=CLIP,
    show_default=True,
    type=float,
    help='Range the intensity is clipped to before the log and again on output. The lower bound must be positive.',
)

BLOCK_OPTIONS = option_group(
    click.option(
        '--block_size',
        default=BLOCK_SIZE,
        show_default=True,
        type=AT_LEAST_ONE,
        help='Side of the square blocks solved independently. At least the raster size solves it as one block.',
    ),
    click.option(
        '--halo',
        default=None,
        show_default='block_size // 10',
        type=click.IntRange(min=0),
        help='Pixels of context solved around each block and discarded.',
    ),
    click.option(
        '--n_threads', default=None, show_default='every core', type=AT_LEAST_ONE, help='Threads to solve on.'
    ),
)


@click.group(help='Despeckle one band of a raster file and write a cloud-optimized GeoTIFF.')
@click.version_option(__version__, prog_name='despeckler')
def cli() -> None:
    pass


@cli.command(name='run_tv', help='Total-variation denoising of any image by split Bregman (denoise_tv_bregman).')
@FILE_OPTIONS
@tv_options(weight=5.0, units='image units')
@BLOCK_OPTIONS
def run_tv(**options: object) -> None:
    run_method('tv', options)


@cli.command(name='run_homomorphic', help=f'Total variation in dB (despeckle_homomorphic). {LINEAR_POWER}')
@FILE_OPTIONS
@tv_options(weight=0.2, units='dB')
@CLIP_OPTION
@BLOCK_OPTIONS
def run_homomorphic(**options: object) -> None:
    run_method('homomorphic', options)


@cli.command(
    name='run_midal', help=f'MIDAL / MuLoG: Gamma likelihood with a TV prior (despeckle_midal). {LINEAR_POWER}'
)
@FILE_OPTIONS
@LOOKS_OPTION
@tv_options(weight=0.2, units='natural-log units')
@click.option(
    '--solver',
    default='direct',
    show_default=True,
    type=click.Choice(SOLVERS),
    help="'direct' folds the likelihood into the TV sweep; 'admm' alternates TV solves and Newton steps.",
)
@click.option('--admm_iter', default=15, show_default=True, type=AT_LEAST_ONE, help="ADMM iterations ('admm' only).")
@click.option(
    '--newton_iter', default=1, show_default=True, type=int, help="Newton steps per ADMM iteration ('admm' only)."
)
@click.option(
    '--warm_start/--no_warm_start',
    default=True,
    show_default=True,
    help="Carry the TV state from one ADMM iteration to the next ('admm' only).",
)
@CLIP_OPTION
@BLOCK_OPTIONS
def run_midal(**options: object) -> None:
    run_method('midal', options)


@cli.command(name='run_bm3d', help=f'MuLoG with a BM3D prior (despeckle_bm3d). {LINEAR_POWER}')
@FILE_OPTIONS
@LOOKS_OPTION
@click.option(
    '--sigma_scale',
    default=1.0,
    show_default=True,
    type=POSITIVE,
    help='Multiplies the noise level handed to BM3D. Larger values smooth more.',
)
@click.option(
    '--admm_iter', default=6, show_default=True, type=AT_LEAST_ONE, help='ADMM iterations, one BM3D pass each.'
)
@click.option('--newton_iter', default=3, show_default=True, type=int, help='Newton steps per ADMM iteration.')
@click.option('--patch_size', default=8, show_default=True, type=AT_LEAST_ONE, help='BM3D patch side.')
@click.option(
    '--step_size',
    default=4,
    show_default=True,
    type=AT_LEAST_ONE,
    help='Stride between reference patches. Smaller is slower and smoother.',
)
@click.option('--search_window', default=24, show_default=True, type=AT_LEAST_ONE, help='Side of the search window.')
@click.option('--max_matches', default=16, show_default=True, type=AT_LEAST_ONE, help='Patches per group.')
@CLIP_OPTION
@BLOCK_OPTIONS
def run_bm3d(**options: object) -> None:
    run_method('bm3d', options)
