### Memory logging helpers (Linux).
# Library imports.
from datetime import datetime
from pathlib import Path

### NOTE: All AI-Made
def read_memory_gb() -> tuple[ float, float ]:
    """Returns the current and peak memory of this process in GB (Linux).

    Returns:
        tuple[float, float]: Current resident memory (VmRSS) and peak resident
            memory (VmHWM) since the process started or since the last
            reset_peak_memory call.
    """
    values = {}
    with open( '/proc/self/status' ) as file:
        for line in file:
            if line.startswith( ( 'VmRSS:', 'VmHWM:' ) ):
                key, amount, _ = line.split()
                values[ key[ :-1 ] ] = int( amount ) / 1e6
    return values[ 'VmRSS' ], values[ 'VmHWM' ]


def reset_peak_memory() -> bool:
    """Resets this process's peak memory counter (VmHWM) to its current memory.

    Lets the next read_memory_gb call report the peak of only the steps after
    the reset. Returns False if the system does not allow the reset.
    """
    try:
        with open( '/proc/self/clear_refs', 'w' ) as file:
            file.write( '5' )
        return True
    except OSError:
        return False


def log_memory( 
    logPath: str, 
    stage: str,
    iteration: int | None = None,
    parameters: list = [],  ) -> None:
    """Appends the current and peak memory of this process to a log file.

    Creates the file with a header line on the first call. Each line is written
    and closed immediately, so it survives if the process is killed afterwards.

    Args:
        logPath (str): Path of the memory log file.
        stage (str): Name of the completed stage, e.g. 'arc state estimated'.
        iteration (int | None): Global iteration, written as its own column.
    """
    if not Path( logPath ).exists():
        with open( logPath, 'w' ) as file:
            file.write( f"Run parameters: {parameters}\n")
            file.write( f"{'time':<10}{'iter':>5}  {'stage':<32}{'RSS GB':>8}{'peak GB':>9}\n" )

    current, peak = read_memory_gb()
    iterText = '' if iteration is None else str( iteration )
    with open( logPath, 'a' ) as file:
        file.write( f'{datetime.now():%H:%M:%S}  {iterText:>5}  {stage:<32}{current:8.2f}{peak:9.2f}\n' )


def log_arc_peak( logPath: str, arc: int, peakGB: float, iteration: int ) -> None:
    """Appends the peak memory reported by an arc process to the run memory log."""
    if not Path( logPath ).exists():
        log_memory( logPath, 'log created', iteration )
    with open( logPath, 'a' ) as file:
        file.write( f'{datetime.now():%H:%M:%S}  {iteration:>5}  '
                    f'{f"arc {arc} estimate":<32}{"":>8}{peakGB:9.2f}\n' )

