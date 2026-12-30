### Library imports.
from pathlib import Path
from datetime import date
import re


### Constant filenames.
# Propagation files
REALARC             = 'arc_real_prop'
REALGLOBAL          = 'global_prop_results'
REFARC              = 'arc_ref_prop'
OBSARC              = 'arc_obs'
ARCBOUNDS           = 'arc_limits.csv'
ESTIMATEARCOUT      = 'arc_estimate_out'
ARCPARAMSFILE       = 'arc_params_estimate.csv'
ARCNORMALEQS        = 'arc_normal_eqs.npz'
ARCRESIDUALS        = 'arc_resids.csv'

# Global
OBSGLOBAL           = 'global_obs'
REFHARMONICS        = 'reference_harmonics.csv'
REFHARMSMAP         = 'reference_anomaly.png'
GLOBALCOV           = 'covariance_'
GLOBALRESIDUALS     = 'global_resids.csv'


# Estimate results.
BESTITER            = 'best_iteration.npz'
BESTHARMS           = 'best_harmonics.csv'
BESTHARMSMAP        = "estimated_anomaly.png"
ESTHARMONICS        = 'estimated_harmonics_'


# Log files
MEMORYLOG           = 'memory_log.txt'
SUMMARYLOG          = 'memory_summary.txt'

# Data keys
KEYHARMCOV          = 'harmonic_cov'
KEYBESTCOV          = 'covariance'
KEYBESTRESULTS      = 'results'
KEYBESTITER         = 'iteration'

# Analysis files.
REALACCEL           = "real_accelerations.png"
REALCOMPONENTS      = "real_components.png"
COMPARISONPLOT      = 'comparison.png'

### Standard directories. 
MULTIARCRUN         = 'multiarc_'
ARCSFOLDER          = 'arc-props/'
ARCPREFIX           = 'arc_'
ITERATIONHISTORY    = 'iters_log/'
SETPREFIX           = "set_"
SETINFO             = 'outcomes.txt'
RUNINFO             = 'run_info.txt'
RUNPREFIX           = 'run_'

# Template file path.
TEMPLATEPATH = 'src/estimation/input_template.yaml'
INPUTYAML = "input.yaml"


def make_folder( path:str, prefix: str, number: int ):
        '''Makes folder with input prefix and number in indicated path.
        If it already exists it only outputs the path. 
        Outputs path to folder.
        
        Args:
            path (str): String. Path to create folder in. 
            prefix (str): String. Prefix of folder. Should be 'set_' or 'run_.
            number (int): Integer. Number of folder.
        
        Returns
            String with directory of folder, including / at the end. 
        '''
        # Folder path. 
        outPath = path + prefix + f'{number:03d}/'
        # Create folder.
        Path( outPath ).mkdir( parents= True, exist_ok= True )

        return outPath


def make_day_folder( path: str ):
    '''Creates a folder for the current date if one does not exist.'''

    # Creates directory for current day if not existing.
    dayPath = path + date.today().strftime( "%Y%m%d" ) + "/"
    Path( dayPath ).mkdir( parents= True, exist_ok= True ) 

    return dayPath


def get_highest_folder( 
    path: str,
    prefix: str
) -> int: 
    '''Gets highest number N of folders named as 'prefixINT' in given path.
    
    Args:
        path (str): String with path where folders are stored.
        prefix (str): String with prefix of numbered folders. '''

    # Defines checking only for directories matching "prefixInt".
    pattern = re.compile( rf"{re.escape( prefix )}(\d+)" )

    # Obtains all the numbered values from the directories. 
    numberedFiles = [
        int( match.group( 1 ) )
        for path in Path( path ).iterdir()
        if path.is_dir() and ( match := pattern.fullmatch( path.name ) )
    ]
    # Returns highest. 
    return max(  numberedFiles, default= 0  )
