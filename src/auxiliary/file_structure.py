### Library imports.
from pathlib import Path

### Constant filenames.
REALARC = 'arc_prop_results'
REALGLOBAL = 'global_prop_results'

OBSARC = 'arc_obs'
OBSGLOBAL = 'global_obs'

ARCBOUNDS = 'arc_limits.csv'

ESTIMATEARCOUT = 'arc_estimate_out'
ESTIMATEARCSTATE = 'arc_estimate_state.csv'

ARCNORMALEQS        = 'arc_normal_eqs.npz'

### Constant directory prefixes. 
ARCPREFIX = 'arc_'

def make_folder( path:str, prefix: str, number: int ):
        '''Makes folder with input prefix and number in indicated path. 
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
