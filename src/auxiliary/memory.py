### Memory logging helpers (Linux).
# Library imports.
from datetime import datetime
from pathlib import Path
import re
import numpy as np
from numpy.typing import NDArray
import os

# Matches e.g. "19:41:26      1  arc 2 estimate      0.62"
# Groups: iteration, arc number, peak memory in GB.
ARC_LINE = re.compile( r"^\S+\s+(\d+)\s+arc (\d+) estimate\s+ obsNum\s+(\S+)\s+(\S+)\s*$" )
SIM_LINE = re.compile( r"^\S+\s+reality simulated\s+(\S+)\s+(\S+)\s*$" )
OBS_LINE = re.compile( r"^\S+\s+observations simulated\s+(\S+)\s+(\S+)\s*$" )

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
    iteration: int | None = None  
    ) -> None:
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
            file.write( f"{'time':<10}{'iter':>5}  {'stage':<32}{'RSS GB':>8}{'peak GB':>9}\n" )

    current, peak = read_memory_gb()
    iterText = '' if iteration is None else str( iteration )
    with open( logPath, 'a' ) as file:
        file.write( f'{datetime.now():%H:%M:%S}  {iterText:>5}  {stage:<32}{current:8.2f}{peak:9.2f}\n' )


def log_arc_peak( 
        logPath: str, 
        arc: int, 
        peakGB: float, 
        iteration: int,
        opType: str ) -> None:
    """Appends the peak memory reported by an arc process to the run memory log."""
    if not Path( logPath ).exists():
        log_memory( logPath, 'log created', iteration )
    with open( logPath, 'a' ) as file:
        file.write( f'{datetime.now():%H:%M:%S}  {iteration:>5}  '
                    f'{f"arc {arc} {opType}":<32}'
                    f'{"":>8}{peakGB:9.2f}\n' )


def read_reality_sim( logPath: str ) -> NDArray: 

    rows = []
    with open( logPath ) as file:
        for line in file:
            match = SIM_LINE.match( line )
            if match:
                rows.append( ( float( match.group( 1 ) ), 
                               float( match.group( 2 ) ) ) )
    if not rows:
        raise ValueError( f"No 'reality simulated' line found in {logPath}" )
    return np.array( rows )


def read_obs_sim( logPath: str ) -> NDArray: 

    rows = []
    with open( logPath ) as file:
        for line in file:
            match = OBS_LINE.match( line )
            if match:
                rows.append( ( float( match.group( 1 ) ), 
                               float( match.group( 2 ) ) ) )
    if not rows:
        raise ValueError( f"No 'reality simulated' line found in {logPath}" )
    return np.array( rows )


def read_arc_peaks( logPath: str ) -> NDArray:
    """Reads the arc estimate peak memories from a run memory log.

    Args:
        logPath (str): Path of the memory log.

    Returns:
        NDArray: One row per arc line: iteration, arc number, peak memory [GB].

    Raises:
        ValueError: If the log contains no arc estimate lines.
    """
    rows = []
    with open( logPath ) as file:
        for line in file:
            match = ARC_LINE.match( line )
            if match:
                rows.append( ( int( match.group( 1 ) ), int( match.group( 2 ) ),
                               int( match.group( 3 ) ), float( match.group( 4 ) ) ) )
    if not rows:
        raise ValueError( f"No 'arc <n> estimate' lines found in {logPath}" )
    return np.array( rows )


def get_memory_summary(
    logPath: str,
) -> tuple[ dict[ int | str, dict[ str, float | int ] ], NDArray ]:
    """Computes the mean and maximum arc estimate peak memory from a memory log,
    per iteration and over all iterations. The memory log is only read.

    Args:
        logPath (str): Path of the memory log to read.
        summaryPath (str | None): If given, the summary is also written to this
            file. Defaults to None (no file).

    Returns:
        dict: One entry per iteration number, plus the key 'all' for all iterations.
            Each entry has 'arcs' (number of arc lines), 'mean' and 'max' (GB),
            and 'maxArc' (arc with the highest peak).

    Examples:
        >>> summary = summarize_arc_peaks( runDir + MEMORYLOG )
        >>> summary[ 'all' ][ 'max' ]
        0.62
    """
    rows = read_arc_peaks( logPath )
    iterations      = rows[ :, 0 ].astype( int )
    arcs            = rows[ :, 1 ].astype( int )
    obsNum          = rows[ :, 2 ].astype( int )
    peaks           = rows[ :, 3 ]


    # Reality sim peak
    sim = read_reality_sim( logPath )
    
    # Observations peak
    obs = read_obs_sim( logPath )
    

    def stats( selPeaks, selArcs ) -> dict[ str, float | int ]:
        return { 'arcs':   int( selPeaks.size ),
                 'mean':   float( selPeaks.mean() ),
                 'max':    float( selPeaks.max() ),
                 'maxArc': int( selArcs[ np.argmax( selPeaks ) ] ) }

    summary: dict = {}
    for iteration in np.unique( iterations ):
        mask = iterations == iteration
        summary[ int( iteration ) ] = stats( peaks[ mask ], arcs[ mask ] )
    summary[ 'all' ] = stats( peaks, arcs )
    summary[ 'real_sim' ] = { 
        'mean': float( sim[0][0] ), 'max': float( sim[0][1] ),
        'arcs': float( "nan" ), 'maxArc': float( "nan" ) }
    summary[ 'obs_sim' ] =  { 
        'mean': float( obs[0][0] ), 'max': float( obs[0][1] ),
        'arcs': float( "nan" ), 'maxArc': float( "nan" ) }

    return summary, obsNum


def save_memory_summary(
    summary: dict,
    summaryPath: str,
    logPath: str,
) -> None:

    # Optional file output.
    with open( summaryPath, "a" ) as file:
        file.write( f"# Peak memory of the arc estimates, from {logPath}\n" )
        file.write( f"#{'iter':>8}  {'arcs':>5}{'mean GB':>10}{'max GB':>9}{'max arc':>9}\n" )
        for key, s in summary.items():
            file.write( f"{key:>9}  {s['arcs']:>5}{s['mean']:10.2f}"
                        f"{s['max']:9.2f}{s['maxArc']:>9}\n" )

# NOTE: MADE BY AI
def available_memory_gb() -> float:
    """RAM (GiB) that can be used without swapping (Linux)."""
    with open( "/proc/meminfo" ) as f:
        info = dict( line.split( ":", 1 ) for line in f )
    return int( info[ "MemAvailable" ].split()[ 0 ] ) / 1024**2

def get_max_workers( 
    globalParams: int,
    arcLen: float, 
    safety: float= 0.0,
    baseMem: float = 0.87,
    baseGlobalParams: int= 117,
    baseArcLenDays: float= 1.0,
) -> int :  

    # Convert arcLen to days.
    arcLen = arcLen / (24*60**2)

    # Base multipliers.
    globMult    = globalParams / baseGlobalParams
    arcLenMult  = arcLen / baseArcLenDays 

    # Combined max memory extrapolation.
    # (Multiplicative combination)
    maxPerWorker = ( ( 0.38*globMult + 0.5 ) * ( 0.46*arcLenMult + 0.41 ) 
        ) / baseMem

    print(f"Max mem per worker:{maxPerWorker:.2f} GB")

    # Number of workers.
    nWorkers = int( ( ( 1 - safety )*available_memory_gb() ) // maxPerWorker )

    if nWorkers < 1: 
        raise MemoryError(
            f"One worker requires {maxPerWorker:.2f} GB. Not enough available."
            f"Available mem: {available_memory_gb():.2f} GB"
        )
    else: 
        nCpu = os.cpu_count()
        assert nCpu is not None

        print(f"Max workers from mem:{nWorkers}")
        
        return min( nWorkers, nCpu )





