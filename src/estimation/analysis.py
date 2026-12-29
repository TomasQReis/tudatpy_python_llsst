# Contains functions pertaining to producing plots and maps for easier analysis 
# of results. 

### Library imports
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.figure as fig
import matplotlib.axes as ax
import numpy as np
from numpy.typing import NDArray

### Tudat imports.
from tudatpy.dynamics.propagation import \
    SimulationResults, MultiArcSimulationResults, SingleArcSimulationResults
from tudatpy.util import result2array

### Local imports. 
from src.environment.harmonics_class import *
from src.auxiliary.file_structure import *
from src.visualization.plotting import *
from src.estimation.multiarc import check_arc_sweep


### File paths. 
# Noise paths. 
NOISEVALSFILE   = "noise_values.csv"
OBSERVATIONSFILE ="observations"

# Reality paths. 
REALSTATESFILE  = "reality_states"
REALMAPFILE     = "real_map.png"
INTEGRATIONFILE = "integration_parameters"
REALHARMONICS   = 'real_harmonics.csv'

# Estimation analysis paths 
ANALYSISFILE    = "estimate_analysis.csv"
RESIDFILE       = 'postfit_residuals.csv'
ERRFILE         = 'formal_error.csv'
ERRORMAPFILE    = "error_map.png"
CORRMATXFILE    = "correlation"
CORRPLOTFILE    = 'correlation.png'
CORRMATXFLAG    = 'FCORRMATX'
RMSFILE         = 'final_rms.csv'


# NOTE: AI-made but verified. 
def cartesian_to_spherical(
    positions: NDArray[ np.float64 ],
    degrees: bool = True,
    lonRange360: bool = True,
) -> NDArray[ np.float64 ]:
    """Converts Cartesian positions to spherical coordinates, row by row.

    Args:
        positions (NDArray[np.float64]): Positions, shape (N, 3), columns x, y, z.
        degrees (bool): Return latitude and longitude in degrees. Defaults to True.
        lonRange360 (bool): Longitude in [0, 360) instead of (-180, 180]. Defaults to False.

    Returns:
        NDArray[np.float64]: Shape (N, 3), columns radius, latitude, longitude.
            Radius in the units of the input.

    Raises:
        ValueError: If positions does not have shape (N, 3).

    Examples:
        >>> cartesian_to_spherical( np.array( [ [ 0.0, 1738e3, 0.0 ] ] ) )
        array([[1.738e+06, 0.000e+00, 9.000e+01]])
    """
    positions = np.asarray( positions, dtype= float )
    if positions.ndim != 2 or positions.shape[ 1 ] != 3:
        raise ValueError( f"positions must have shape (N, 3), got {positions.shape}" )

    x, y, z = positions[ :, 0 ], positions[ :, 1 ], positions[ :, 2 ]

    radius    = np.sqrt( x**2 + y**2 + z**2 )
    latitude  = np.arctan2( z, np.hypot( x, y ) )    # -90° to 90°
    longitude = np.arctan2( y, x )                   # -180° to 180°

    if lonRange360:
        longitude = np.mod( longitude, 2 * np.pi )   # 0° to 360°
    if degrees:
        latitude, longitude =  np.rad2deg( latitude ) , np.rad2deg( longitude )

    return np.column_stack( [ radius, latitude, longitude ] )

# Slice size for desired degree of analysis. 
def get_slice_size( degree: int, coordinate: str ):
    """Returns the largest whole-degree slice for the desired coordinate given
    a harmonic degree up to 420. If degree would only result in fractional (<1) 
    slices returns 0.25 or 0.5.
    
    Args:
        degree (int): Harmonic degree that limits slice. 
        coordinate (str): Spherical coordinate of slice. Accepts latitude 'lat' or longitude 'lon'.
        
    Returns:
        float: Slice size in degrees. 
        
    Examples:
        >>> get_slice_size( 6, "lon" )
        60
        >>> get_slice_size( 6, "lat" )
        20
    """

    # Input check.
    if not isinstance( degree, int ) or isinstance( degree, bool ) or degree < 0:
        raise ValueError( f"degree must be a non-negative integer. Got {degree!r}" )
    if degree > 420:
        raise ValueError( f"degree must be smaller than or equal to 420. Got {degree}")

    # Match target slice to coordinate. 
    match coordinate:
        case "lat":
            totalAngle = 180
            targetSlice = totalAngle / ( degree+1 )
        case "lon":
            totalAngle = 360
            targetSlice = totalAngle / degree
        case _:
            raise ValueError(
                "Coordinate should be either 'lat' or 'lon'."
            )

    # Whole slices. 
    slicesWhole = [ d for d in range( 1, totalAngle+1 ) if totalAngle % d == 0 ]
    # Partial slices.
    slicesSmall = [0.25, 0.5]

    # For target slices smaller than 1 use either 0.5º or 0.25º.
    if targetSlice < 1:
        return max( d for d in slicesSmall if d <= targetSlice)
    else:
        return max( d for d in slicesWhole if d <= targetSlice)

# Position index for given grid slicing. 
def get_position_index( 
        lats: NDArray, 
        lons: NDArray, 
        latSlice: float, 
        lonSlice: float ) -> tuple[ 
            NDArray[ np.int16 ], NDArray[ np.int16 ], int, int 
            ]:
    """Returns the indices of cells for a given spherical grid with latitude and
    longitudinal slices as given in inputs. Latitude must be constrained to -90º 
    +90º and longitude between 0º and 360º. 
    
    If an position is on the border of a cell, it will return as being in the 
    previous cell. If this occurs on the first cell it simply uses the floor
    division.
    
    Args:
        lats (NDArray): array of latitude positions. Given in degrees.
        lons (NDArray): array of longitude positions. Given in degrees. 
        latSlice (float): size of latitudinal grid slice. Given in degrees.
        lonSlice (float): size of longitudinal grid slice. Given in degrees.
        
    Returns:
        latIdx (NDArray): array of indices for the latitudinal position.
        lonIdx (NDArray): array of indices for the longitudinal position. 
        nLat (int): number of latitudinal slices. 
        nLon (int): number of longitudinal slices.
        
    Examples:
        >>> lats= np.array([ -15, 0, 15 ])
        >>> lons= np.array([ 190, 180, 160])
        >>> get_position_cell( lats, lons, 60, 30 )
        (array([2,2,3]), array([3,3,2]), 6, 6)"""

    # Number of cells along each coordinate. 
    nLat, nLon = int( 180 // latSlice ) , int( 360 // lonSlice )

    # Modf division of 
    # Lats +90 to prevent negative indices. 
    latIdxRemainder, latIdx = np.modf( ( np.asarray( lats ) + 90.0 ) / latSlice )
    lonIdxRemainder, lonIdx = np.modf( np.asarray( lons ) / lonSlice )

    # Checks for points at borders (Where fractional part is zero)
    latIdxBorders = np.argwhere( latIdxRemainder == 0 )
    lonIdxBorders = np.argwhere( lonIdxRemainder == 0 )
    # Sets cell of borders as the previous cell. 
    # If first cell disregards. 
    latIdx[ latIdxBorders ] = latIdx[ np.where(
            latIdxBorders - 1 >= 0, latIdxBorders-1, latIdxBorders )
        ]
    lonIdx[ lonIdxBorders ] = lonIdx[ np.where(
            lonIdxBorders - 1 >= 0, lonIdxBorders-1, lonIdxBorders )
        ]
    
    return latIdx.astype( int ) , lonIdx.astype( int ) , nLat, nLon

# TODO: Maybe deprecated. 
def get_flags( filePath: str, starter: str= '#- ', flags: list[ str ]= ['FCORRMATX']):

    # TODO: Make this output a dictionary with flag keys and values. 
    # Empty flag value list. 
    flagsVals = []
    with open( filePath ) as file:
        # Read line by line. 
        for line in file:
            # Check when flag starter occurs.
            if line.startswith( starter ):
                for flag in flags:
                    # If flag identifier.
                    if flag in line: 
                        # Reads value and continues to next flag. 
                        flagsVals.append( int( line.strip()[-1] ) ) 
                        continue
    # Error for no flags. 
    if not flagsVals:
        raise ValueError( f"No data found for flags in {filePath}" )
    return flagsVals


def load_harmonics_data(
    runDir: str
    ) -> tuple[ list[ harmonicsClass ], list[ str ] ]: 

    # Load real harmonics.
    realHarms = harmonicsClass.from_file( 
        filePath= runDir + REALHARMONICS )
    # Load estimated harmonics.
    estdHarms = harmonicsClass.from_file(
        filePath= runDir + BESTHARMS )
    # Load reference harmonics.
    refrHarms = harmonicsClass.from_file(
        filePath= runDir + ITERATIONHISTORY + ESTHARMONICS + '000.csv'
    )

    # Make estimate error harmonics.
    estdError = realHarms.from_difference( estdHarms )
    # Reference error.
    refrError = realHarms.from_difference( refrHarms )

    harmsList = [ realHarms, estdHarms, refrHarms, estdError, refrError ]
    keysList  = [ 'Real Field', 'Estimated Field', 'Reference Field',
                  'Estimate Error', 'Reference Error' ]

    return harmsList, keysList


# NOTE: MADE BY AI.
def get_matched_epochs(
    epochs1: NDArray,
    epochs2: NDArray,
    tolerance: float= 1e-6
) -> NDArray:
    """
    Finds which epochs of the larger array also appear in the smaller array.
    Epochs match if they differ by no more than the tolerance, which only
    serves to absorb floating point rounding.

    Example:
        get_matched_epochs( [0., 10., 20., 30.], [10., 30.] ) -> [1, 3]

    Args:
        epochs1 (NDArray): one-dimensional array of epochs.
        epochs2 (NDArray): one-dimensional array of epochs.
        tolerance (float): largest difference between matching epochs, in
            seconds. Should be well below the epoch spacing. Defaults to 1e-6,
            a few times the float spacing of J2000 epochs (1.2e-7 at 1e9 s).

    Returns:
        NDArray: indices of the matching epochs in the larger array, in
            ascending order. If both are the same size, indices are of epochs1.
    """
    # Determines which array is larger.
    if np.size( epochs1 ) >= np.size( epochs2 ):
        largerEpochs = epochs1
        smallerEpochs = epochs2
    else:
        largerEpochs = epochs2
        smallerEpochs = epochs1

    # Range of values that each epoch of the larger array can match with.
    lowerBounds = np.asarray( largerEpochs ) - tolerance
    upperBounds = np.asarray( largerEpochs ) + tolerance

    # Counts the smaller array epochs below each bound. If the counts differ,
    # there is an epoch between the bounds, i.e. a match.
    sortedEpochs = np.sort( smallerEpochs )
    countBelowLower = np.searchsorted( sortedEpochs, lowerBounds, side= 'left' )
    countBelowUpper = np.searchsorted( sortedEpochs, upperBounds, side= 'right' )

    isMatched = countBelowUpper > countBelowLower
    matchedIdx = np.flatnonzero( isMatched )

    return matchedIdx


class gravAnomMapper():
    def __init__(
        self,
        runDir: str,
        degree: int,
    ) -> None:

        self.runDir = runDir
        self.degree = degree

    def load_data( self ) -> None:

        # Loads real, estimated and reference harmonics.
        self.realHarms = harmonicsClass.from_file( self.runDir + REALHARMONICS )
        self.realHarms.truncate( self.degree )
        self.estdHarms = harmonicsClass.from_file( self.runDir + BESTHARMS )
        self.refrHarms = harmonicsClass.from_file( 
            self.runDir + ITERATIONHISTORY + ESTHARMONICS + '000.csv' )

    def map_real( 
        self,
        title: str= 'Real Gravity Anomaly',
        show: bool= False,
        save: bool= False,
        name: str= REALMAPFILE 
    ) -> None:

        pyshtoolsClass.from_harmonicsClass( 
            self.realHarms ).plot_gravity_anomaly(
                title= title,
                show= show,
                save= save,
                fileDir= self.runDir,
                fileName= name
            )

    def map_estimated(
        self,
        title: str= 'Estimated Gravity Anomaly',
        show: bool= False,
        save: bool= False,
        name: str= BESTHARMSMAP 
    ) -> None:

        pyshtoolsClass.from_harmonicsClass( 
            self.estdHarms ).plot_gravity_anomaly(
                title= title,
                show= show,
                save= save,
                fileDir= self.runDir,
                fileName= name
            )

    def map_reference(
        self,
        title: str= 'Reference Gravity Anomaly',
        show: bool= False,
        save: bool= False,
        name: str= REFHARMSMAP 
    ) -> None:

        pyshtoolsClass.from_harmonicsClass( 
            self.refrHarms ).plot_gravity_anomaly(
                title= title,
                show= show,
                save= save,
                fileDir= self.runDir,
                fileName= name
            )

    def get_difference(
        self,
        difference: str,    
        relative: str= 'real'
    ) -> harmonicsClass:

        if difference == relative:
            raise ValueError(
                "Same harmonics requested. Difference would be zero."
            )

        match difference:
            case 'real': diffHarms = self.realHarms
            case 'ref': diffHarms = self.refrHarms
            case 'est': diffHarms = self.estdHarms
            case _: raise ValueError(
                f"Given difference field not recognized. Got:{difference}" )
        match relative:
            case 'real': relHarms = self.realHarms
            case 'ref': relHarms = self.refrHarms
            case 'est': relHarms = self.estdHarms
            case _: raise ValueError(
                f"Given relative-to field not recognized. Got:{relative}" )

        resultHarms = relHarms.from_difference( diffHarms )

        return resultHarms
    
    def map_difference(
        self,
        difference: str,
        name: str,
        title: str= 'Gravity Anomaly Difference',
        relative: str= 'real',
        show: bool= False,
        save: bool= False,
    ):

        pyshtoolsClass.from_harmonicsClass(
            self.get_difference( difference, relative )
        ).plot_gravity_anomaly(
            title= title,
            colorBarLabel= "Radial Gravity Anomaly Difference [mGal]",
            show= show,
            save= save,
            fileDir= self.runDir,
            fileName= name,
            absolute= False
        )
    
    def map_error( self,
        difference: str,
        name: str,
        title: str= 'Gravity Anomaly Error',
        relative: str= 'real',
        show: bool= False,
        save: bool= False,
    ):

        pyshtoolsClass.from_harmonicsClass(
            self.get_difference( difference, relative )
        ).plot_gravity_anomaly(
            title= title,
            colorBarLabel= "Radial Gravity Anomaly Error [mGal]",
            show= show,
            save= save,
            fileDir= self.runDir,
            fileName= name,
            absolute= True
        )
        

class rmsPlotter(): 
    def __init__(
        self,
        runDir: str
        ) -> None:

        self.runDir = runDir

        self.dataKeys : list[ str ] | None = None
        self.data : dict | None = None

        self.plotKeys = []
        self.scatterKeys = []

    def check_data( self ) -> None:
        if self.data is None:
            self.load_data()
    # Defined by subclass. 
    def load_data(self) -> None : pass
    # Defined by subclass.  
    def get_rms( self, dataKeys: str | None= None 
        ) -> tuple[ NDArray, NDArray ]: raise NotImplementedError( 
            f"{type( self ).__name__} must implement get_rms()" )
    
    def plot_single_rms(
        self,
        dataKey: str,
        xAxisLabel: str,
        yAxisLabel: str,
        title: str= 'RMS Plot',
        yScale: str= 'log',
        show: bool= False,
        save: bool= False,
        path: str | None= None,
        name: str= 'rms_plot.png'
    ) -> None :
        """
        Plots the RMS history of a single data entry. The data key is used as
        the plot label.
        Args:
            dataKey (str): key of the data entry to plot, passed to get_rms.
            xAxisLabel (str): label of the x axis.
            yAxisLabel (str): label of the y axis.
            title (str): title of the plot. Defaults to 'RMS Plot'.
            yScale (str): scale of the y axis (e.g. 'log', 'linear'). Defaults to 'log'.
            show (bool): whether to show the plot. Defaults to False.
            save (bool): whether to save the plot to file. Defaults to False.
            path (str | None): directory to save the plot in. Defaults to None.
            name (str): file name of the saved plot. Defaults to 'rms_plot.png'.
        Returns:
            None
        """
        
        self.check_data()
        if path is None: path = self.runDir
        
        xVals, rmsVals = self.get_rms( dataKey )

        graph = graph_2d()

        graph.make_figs_axes()
        
        graph.set_plot_title( title )
        graph.set_xAxis_labels( xAxisLabel )
        graph.set_yAxis_labels( yAxisLabel )
        graph.set_axis_scale( yScale= yScale )
        graph.set_axis_grid()

        graph.add_lineplot(
            xVals= xVals,
            yVals= rmsVals,
            label= dataKey,
        )

        graph.set_axis_legend()

        graph.plot(
            show= show,
            save= save,
            path= path,
            fileName= name
        )
        
        graph.close()
        
    def plot_multi_rms( 
        self,
        xAxisLabel: str,
        yAxisLabel: str= 'RMS',
        title: str= 'RMS Plot',
        yScale: str= 'log',
        show: bool= False,
        save: bool= False,
        path: str | None= None,
        name: str= 'rms_plot.png',
        ):
        """
        Plots the RMS histories of several data entries in a single figure.
        Each data key is used as the label of its line.

        Args:
            xAxisLabel (str): label of the x axis.
            yAxisLabel (str): label of the y axis.
            title (str): title of the plot. Defaults to 'RMS Plot'.
            yScale (str): scale of the y axis (e.g. 'log', 'linear'). Defaults to 'log'.
            show (bool): whether to show the plot. Defaults to False.
            save (bool): whether to save the plot to file. Defaults to False.
            path (str | None): directory to save the plot in. Defaults to None.
            name (str): file name of the saved plot. Defaults to 'rms_plot.png'.
            dataKeys (list[str] | None): keys of the data entries to plot. If None,
                all keys in self.dataKeys are plotted. Defaults to None.
        
        Returns:
            None
        """
        self.check_data()
        
        # If no given keys iterates through all available as line plots. 
        if not self.plotKeys and not self.scatterKeys:
            assert self.dataKeys is not None
            self.plotKeys = self.dataKeys
        if path is None: path = self.runDir

        graph = graph_2d()

        graph.make_figs_axes()

        graph.set_plot_title( title )
        graph.set_xAxis_labels( xAxisLabel )
        graph.set_yAxis_labels( yAxisLabel )
        graph.set_axis_scale( yScale= yScale )
        graph.set_axis_grid()

        if self.plotKeys:
            for key in self.plotKeys:
                # Calculates each rms from data. 
                xVals, rmsVals = self.get_rms( key )
                # Adds plot for each key.
                graph.add_lineplot(
                    xVals= xVals,
                    yVals= rmsVals,
                    label= key
                )
        if self.scatterKeys is not None:
            # Same process but for satterplots. 
            for key in self.scatterKeys:
                xVals, rmsVals = self.get_rms( key )
                graph.add_scatterplot(
                    xVals= xVals,
                    yVals= rmsVals,
                    label= key
                )

        graph.set_axis_legend()
        graph.plot(
            show= show,
            save= save,
            path= path,
            fileName= name
        )
        graph.close()


class harmonicsRmsPlotter( rmsPlotter ):

    def load_data(self) -> None:

        self.data = {}
        self.dataKeys = []
        
        # Keys for reference. 
        # [ 'Real Field', 'Estimated Field', 'Reference Field', 
        #   'Estimate Error', 'Reference Error' ]
        harmsList, self.dataKeys = load_harmonics_data( 
            runDir= self.runDir )
        
        for harmonics, key in zip( harmsList, self.dataKeys ):
            self.data[ key ] = harmonics

        self.plotKeys = [ 'Real Field', 'Reference Error' ]
        self.scatterKeys = [ 'Estimated Field', 'Estimate Error' ]

    def get_rms(
        self, 
        dataKey: str
        ) -> tuple[ NDArray | None, NDArray | None ]:

        assert self.data is not None
        
        assert isinstance( self.data[ dataKey ], harmonicsClass )
        degrees, rms = self.data[ dataKey ].rms_per_degree()

        return degrees, rms


class correlationPlotter():

    def __init__(
        self,
        runDir: str,
        ) -> None:
        self.runDir = runDir 

    def load_correlation(
        self,
        splitCov: bool= True,
        degree: int | None= None, 
        covArr: NDArray | None= None
        ) -> None :

        if not degree:
            # Degree from last element of estimated harmonics degree col.
            self.degree = int( np.loadtxt( 
                self.runDir + BESTHARMS, delimiter= ",",
                skiprows= 1,
                )[ -1,0 ] )
            assert isinstance( self.degree, int )

        # TODO: Add other global covariance keys as they are added.
        if splitCov: covKey = [KEYHARMCOV]; corrDict = {}
        else: covKey = KEYBESTCOV

        
        for key in covKey:
            # If no input covariance matrix... 
            if not covArr:
                # Iterates through keys. 
                covArr = np.load(
                    file= self.runDir + BESTITER
                )[ key ]

                assert isinstance( covArr, np.ndarray )

            # Individual standard deviations. 
            sigma = np.sqrt( np.diag( covArr ) )
            # Matrix of sigma products matching covArr.
            sigmaArr = np.outer( sigma, sigma )
            # Correlation matrix.
            corrArr = covArr / sigmaArr

            #Quick validity check. 
            assert np.allclose( np.diag( corrArr ), 1.0 )

            corrDict[ key ] = corrArr

        self.corrDict = corrDict
        
    def get_harmonic_ticks(
        self,
        degree: int,
        fmt: str= 'raw',
        markedDegrees: NDArray | None= None
    ):
        """Returns axis tick positions and labels marking where the C and S
        coefficients of each degree start in a harmonics coefficient vector.
        NOTE: Assumes an order-up-to-degree coefficient list (maxDegree = maxOrder).

        Args:
        - degree (int): Maximum degree of the estimated harmonics coefficients.
        - fmt (str): Coefficient arrangement of the vector being plotted.
            - 'raw': tudat ordering, all C coefficients first, then all S
              (C20..CNN, S21..SNN).
            - 'per_deg': grouped by degree, C then S for each degree
              (C20..C22, S21..S22, C30..C33, S31..S33, ...).
        - markedDegrees (NDArray | None): Degrees to place ticks at. Defaults to
          every degree from 2 up to `degree`.

        Returns:
        - positions (list[int]): Index of the first coefficient of each marked block.
        - labels (list[str]): Tick label per position, e.g. 'C3' or 'S3'.

        Example (degree=3):
        - fmt='raw'     -> [0, 3, 7, 9], ['C2', 'C3', 'S2', 'S3']
        - fmt='per_deg' -> [0, 3, 5, 9], ['C2', 'S2', 'C3', 'S3']"""
        # Marked degrees defaults to none.
        if markedDegrees is None:
            markedDegrees = np.arange( 2, degree + 1, 1 )

        # Number of cosine coefficients. 
        nCos, _ = get_coefficient_index( degree ) 

        # NOTE: Needs changing if arrangement of coefficients is altered. 
        positions, labels = [], []
        match fmt:
            case 'raw': 
                for n in markedDegrees:
                    cosBefore, _ = get_coefficient_index( n - 1 )     # C coefficients of degrees 2..n-1
                    positions.append( cosBefore )
                    labels.append( f'C{n}' )
                for n in markedDegrees:
                    _, sinBefore = get_coefficient_index( n - 1 )     # S coefficients of degrees 2..n-1
                    positions.append( nCos + sinBefore )
                    labels.append( f'S{n}' )
            case 'per_deg':
                degBefore = 0
                for n in markedDegrees:
                    # Indices for start of degrees. 
                    cosBefore, sinBefore = get_coefficient_index( n - 1 )
                    degBefore = sum( [ cosBefore, sinBefore ] )
                    # Positions and labels.  
                    positions.append( degBefore )
                    labels.append( f'C{n}' )
                    positions.append( degBefore + n+1 )
                    labels.append( f'S{n}' )
            case _: 
                raise ValueError(
                    f'Format not recognized. Should be "raw" or "per_deg". Got: {fmt}'
                )

        return positions, labels

    def plot_harmonics_correlation_per_degree(
        self,
        corrKey: str,
        markedDegrees: NDArray | None= None,
        title: str= 'Correlation Matrix',
        save: bool= False,
        show: bool= False
    ):
        corrArr = self.corrDict[ corrKey ]
        
        # Rearrange raw correlation array. 
        order, _ = get_per_degree_index( degree= self.degree )
        newCorr = corrArr[ np.ix_( order, order ) ]

        self.plot_harmonics_correlation(
            corrKey= corrKey,
            corrArr= newCorr,
            markedDegrees= markedDegrees,
            title= title,
            save= save,
            show= show,
            fmt= 'per_deg'
        )
        
    def plot_harmonics_correlation( 
        self,
        corrKey: str,
        corrArr: NDArray | None= None,
        markedDegrees: NDArray | None= None,
        title: str= 'Correlation Matrix',
        fmt: str= 'raw',
        save: bool= False,
        show: bool= False
        ):

        if corrArr is None:
            corrArr = self.corrDict[ corrKey ]
        assert isinstance( corrArr, np.ndarray )

        size = np.shape( corrArr )[0]

        fig, ax = plt.subplots( figsize= ( 9, 4.5 ) )

        mesh = ax.pcolormesh( 
            np.arange( 0, size+1, 1 ), np.arange( 0, size+1, 1 ), 
            np.abs( corrArr ), cmap= "RdYlGn", vmin= 0, vmax= 1, shading= "auto" )
        
        fig.colorbar( mesh, ax= ax, label= "Correlation [-]" )

        # Degree markers on both axes.
        positions, labels = self.get_harmonic_ticks(
            degree= self.degree, 
            markedDegrees= markedDegrees,
            fmt= fmt )
        ax.set_xticks( positions, labels, rotation= 90, fontsize= 7 )
        ax.set_yticks( positions, labels, fontsize= 7 )
        

        # Labels
        ax.set_xlabel( "Harmonic Coefficient of Degree" )
        ax.set_ylabel( "Harmonic Coefficient of Degree" )

        # Aspect ratio and title
        ax.set_aspect( "equal" )
        ax.set_title( title )

        if save: fig.savefig( fname= self.runDir )
        if show: plt.show()

        plt.close()


class observationPlotter():
    
    def __init__(
        self,
        runDir: str,
        ) -> None:

        self.runDir = runDir 

        self.epochs = np.empty(0)
        self.lats = np.empty(0)
        self.lons = np.empty(0)

    def get_propagation( 
        self, 
        realStatesPath: str | None= None, 
        multiArc: bool= True ) -> None:

        if not realStatesPath:
            propagationPath = self.runDir
        else: propagationPath = realStatesPath

        # Check if multi-arc propagation. 
        # TODO: Should be made into a 'read from input file' option. 
        if multiArc: 

            # Get highest arc.
            topArc = get_highest_folder( propagationPath, prefix= ARCPREFIX )

            # Sweep through arcs and add results.
            for arc in range( topArc+1 ):
                arcDir = make_folder( propagationPath, ARCPREFIX, arc )

                arcResults = SingleArcSimulationResults.load_from_binary( # type: ignore
                    path= arcDir + REALARC
                )

                dependentArr = result2array( arcResults.dependent_variable_history )
                # NOTE: Dependents list should be expanded as necessary. 
                self.epochs = np.concat( ( self.epochs, dependentArr[ :,0 ] ) )
                self.lats = np.concat( ( self.lats, np.rad2deg( dependentArr[ :,1 ] ) ) )
                # Convert longitude results to 0º / 360º range by adding 180
                self.lons = np.concat( ( self.lons, np.rad2deg( dependentArr[ :,2 ] ) + 180 ) )

        else: 

            simulationResults = SingleArcSimulationResults.load_from_binary( # type: ignore
                path= propagationPath ) 
            
            dependentArr = result2array( simulationResults.dependent_variable_history )

            self.epochs = np.concat( ( self.epochs, dependentArr[ :,0 ] ) )
            self.lats = np.concat( ( self.lats, np.rad2deg( dependentArr[ :,1 ] ) ) )
            # Convert longitude results to 0º / 360º range by adding 180
            self.lons = np.concat( ( self.lons, np.rad2deg( dependentArr[ :,2 ] ) + 180 ) )

    def plot_ground_track( 
        self,
        latSlice: float,
        lonSlice: float ) -> tuple[ fig.Figure, ax.Axes ]: 

        # Create plot showing trajectory.
        fig, ax = plt.subplots( figsize= ( 9, 4.5 ) )
        ax.plot( self.lons, self.lats, linestyle= "", marker= ".", label= "Trajectory" )

        ax.set_ylim( bottom= -90, top= 90 )
        ax.set_yticks( np.arange( -90, 91, latSlice ) )
        ax.set_ylabel( "Latitude [deg]" )

        ax.set_xlim( left= 0, right= 360 )
        ax.set_xticks( np.arange( 0, 361, lonSlice ) )
        ax.set_xlabel( "Longitude [deg]" )

        ax.set_aspect( "equal" )
        ax.set_title( "Ground track" )

        ax.grid()

        plt.show()

        return fig, ax

    def plot_observation_density( 
        self,

        title: str,

        forceSlice: bool= False,
        lonSlice: float= 0.0,
        latSlice: float= 0.0,
        degreeSlice: int= 0,

        show: bool= False,
        save: bool= False,
        fname: str= "observation_density.png"
        ) -> None:

        # Impose input slice sizes. 
        if forceSlice: 
            maxLongDegree = 360 // ( 2*lonSlice)
            maxLatDegree = 180 // latSlice - 1

            if lonSlice <= 0 or latSlice <= 0:
                raise ValueError(
                    "Slice size cannot be equal or smaller than zero." \
                    f"Long Slice: {lonSlice} - Lat Slice: {latSlice}"
                )
            elif lonSlice >= 360 or latSlice >= 180:
                raise ValueError(
                    "Slice size cannot be equal to, or larger than entire sphere." \
                    "Longitude slice < 360º - Latitude slice < 180º" \
                    f"Long Slice: {lonSlice} - Lat Slice: {latSlice}"
                )
            
            # Warn of degree limitation with given slices. 
            print(f"WARNING: observation density valid up to degree: {min(
                maxLatDegree, maxLongDegree
                ) }")
        else:
            if degreeSlice > 420: 
                raise ValueError(
                    "ERROR: Provided degree must be smaller than 420."
                )
            elif degreeSlice <= 2:
                raise ValueError(
                    "ERROR: Provided degree must be larger than 2."
                )

            print(f"Slicing to ensure validity up to degree {degreeSlice}")

            lonSlice = get_slice_size( degree= degreeSlice, coordinate= "lon" )
            latSlice  = get_slice_size( degree= degreeSlice, coordinate= "lat" )

        # Find gridsize and indices for position
        latIdx, lonIdx, latNum, lonNum = get_position_index(
            lats= self.lats,
            lons= self.lons,
            latSlice= latSlice,
            lonSlice= lonSlice
        )

        # Initialize empty bins.
        bins = np.zeros( ( latNum, lonNum ) )

        # Sweep through states and check number of passes per grid. 
        # Assigns unique ID to each cell.
        cellID = latIdx * latNum + lonIdx
        # Identify where ID changes (New cell entered = Pass).
        passOccurs = np.zeros( len( cellID ), dtype= bool )
        passOccurs[ np.argwhere( cellID[ 1: ] != cellID[ :-1 ] ) ] = True

        # Add to corresponding bin. 
        np.add.at( bins, ( latIdx[ passOccurs ], lonIdx[ passOccurs ] ), 1 )
        # Adds last cell in path as this is not detected as a switch. 
        np.add.at( bins, ( latIdx[ -1 ], lonIdx[ -1 ] ), 1 )

        # Plots. 
        limit = np.max( bins )
        
        fig, ax = plt.subplots( figsize= ( 9, 4.5 ) )
        mesh = ax.pcolormesh( 
            np.arange( 0, 361, lonSlice ), np.arange( -90, 91, latSlice ), 
            bins, cmap= "Blues", vmin= 0, vmax= limit, shading= "auto" )
        
        fig.colorbar( mesh, ax= ax, label= "Number of Passes [-]",
                      format= "%d" )
    
        # Set axis ticks. 
        if latSlice < 15: latGrid = 15 
        else: latGrid = latSlice
        if lonSlice < 30: lonGrid = 30
        else: lonGrid = lonSlice
        ax.set_ylim( bottom= -90, top= 90 )
        ax.set_yticks( np.arange( -90, 91, latGrid ) )
        ax.set_xlim( left= 0, right= 360 )
        ax.set_xticks( np.arange( 0, 361, lonGrid ) )
        ax.grid()
    
        # Labels
        ax.set_xlabel( "Longitude [deg]" )
        ax.set_ylabel( "Latitude [deg]" )

        # Aspect ratio and title
        ax.set_aspect( "equal" )
        ax.set_title( title )

        if save: fig.savefig( fname= self.runDir + fname)
        if show: plt.show()

        plt.close()
        

class orbitPlotter():

    def __init__(
        self,
        runDir: str
        ) -> None:

        self.runDir = runDir

    def get_propagation_results(
        self,
        startArc: int = 0,
        endArc: int | None= None,
        propPath: str | None = None, 
        propName: str | None = None,
        multiArc: bool= True 
        ) :

        self.epochs = np.empty( 0 )
        self.states = np.empty( (0,6) )
        self.accels = np.empty( (0,6) ) #TODO: Make size dependent on sc num.

        if endArc is None:
            endArc = get_highest_folder(
                path= self.runDir,
                prefix= ARCPREFIX
            )
        
        check_arc_sweep( self.runDir, startArc, endArc )

        # Check if no propName. Reads reality in default case. 
        if propName is None:
            propName = REALARC

        # Checks for specific propagation (.tudat) file for analysis.
        if propPath is not None:
            dependents = result2array( SingleArcSimulationResults.load_from_binary( # type: ignore
                path= propPath
            ).dependent_variable_history )
            states = result2array( SingleArcSimulationResults.load_from_binary( # type: ignore
                path= propPath
            ).state_history )

            self.epochs = dependents[ :, 0 ]
            self.states = states[ :, 1:7 ]
            self.accels = dependents[ :, 3:9 ] #TODO: Make dependent on sc num.

        # If multi-arc, sweeps through all arcs in runDir. 
        if multiArc:
            # Sweeps through arcs. 
            for arc in range( endArc + 1 ):

                arcPath = make_folder(
                    path= self.runDir,
                    prefix= ARCPREFIX,
                    number= arc
                )
                # Extracts prop data in array format.
                dependents = result2array( SingleArcSimulationResults.load_from_binary( # type: ignore
                    path= arcPath + propName
                ).dependent_variable_history ) 
                states = result2array( SingleArcSimulationResults.load_from_binary( # type: ignore
                    path= arcPath + propName
                ).state_history )

                # Adds data to attributes.
                # Follows ordering of make_dependent_variables in environment.py
                self.epochs = np.concat( ( self.epochs, dependents[ :, 0 ] ) )
                self.states = np.vstack( ( self.states, states[ :, 1:7 ] ))
                #TODO: Make size dependent on sc num.
                self.accels = np.vstack( ( self.accels, dependents[ :, 3:9 ] ) )

        return dependents

    def plot_position_components(
        self, 
        save: bool= False,
        show: bool= False,
        name: str | None = REALACCEL,
        title: str= "Position Components",
        ): 

        graph = graph_2d()
        
        graph.make_figs_axes( rows= 3, cols= 1 )

        graph.set_plot_title( title )

        graph.set_yAxis_labels( f"X-coordinate [m]", axRow= 0 )
        graph.set_yAxis_labels( f"Y-coordinate [m]", axRow= 1 )
        graph.set_yAxis_labels( f"Z-coordinate [m]", axRow= 2 )
        graph.set_xAxis_labels( "Seconds Since Start [s]", axRow= 2 )

        for i in range( 3 ):
            graph.add_lineplot(
                    xVals= self.epochs - self.epochs[0],
                    yVals= self.states[:, i],
                    label= "",
                    axRow= i ,
                )
        
        graph.set_axis_grid()

        graph.plot(
            show= show,
            save= save,
            path= self.runDir,
            fileName= name
        )

    def plot_acceleration_components( 
        self, 
        save: bool= False,
        show: bool= False,
        name: str | None = REALACCEL,
        title: str= "Acceleration Components",
        ): 

        graph = graph_2d()

        graph.make_figs_axes( rows= 3, cols= 1 )

        graph.set_plot_title( title )

        graph.set_yAxis_labels( f"Acceleration-X [$m/s^2$]", axRow= 0 )
        graph.set_yAxis_labels( f"Acceleration-Y [$m/s^2$]", axRow= 1 )
        graph.set_yAxis_labels( f"Acceleration-Z [$m/s^2$]", axRow= 2 )
        graph.set_xAxis_labels( f"Seconds since start [s]", axRow= 2 )


        for i in range( 3 ):
            graph.add_lineplot(
                    xVals= self.epochs - self.epochs[0],
                    yVals= self.accels[:, i],
                    label= "First SC",
                    axRow= i ,
                )
            graph.add_lineplot(
                    xVals= self.epochs - self.epochs[0],
                    yVals= self.accels[:, 3+i],
                    label= "Second SC",
                    axRow= i ,
                )
        
        graph.set_axis_grid()

        graph.plot(
            show= show,
            save= save,
            path= self.runDir,
            fileName= name
        )

        graph.close()

    def get_coordinate_values(
        self,
        valType: str,
        coord: str
    ) -> tuple[ NDArray, str ]:

        match coord:
            case "x": coordIdx = 0
            case "y": coordIdx = 1
            case "z": coordIdx = 2
            case _: raise ValueError(
                f"Coordinate not recognized. Got {coord}."
            )

        match valType:
            case "pos": 
                return self.states[ :, coordIdx ], "Position [$m$]"
            case "vel":
                return self.states[ :, 3 + coordIdx ], "Velocity [$m/s$]"
            case "acc": 
                return self.accels[ :, coordIdx ], "Acceleration [$m/s^2$]"
            case _: raise ValueError(
                f"Value type not recognized. Got {valType}"
            ) 
        
    def plot_per_component_comparison(
        self, 
        save: bool= False,
        show: bool= False,
        name: str | None = REALCOMPONENTS,
        title: str= "Component Comparison",
        type1: str = "pos",
        type2: str = "vel",
        coords: list[ str ] = [ "x", "y", "z" ]
        ):      
    
        graph = graph_2d()
        
        graph.make_figs_axes( rows= len( coords ), cols= 1 )

        graph.set_plot_title( title )

        graph.set_xAxis_labels( "Seconds Since Start [s]", 
                                axRow= len( coords ) - 1 )

        for row, coord in enumerate( coords ):

            vals1, axisLabel1 = self.get_coordinate_values( type1, coord )
            vals2, axisLabel2 = self.get_coordinate_values( type2, coord )

            graph.set_yAxis_labels(
                axRow= row,
                yAxisLabel= f"{coord}-" + axisLabel1
            )

            graph.add_lineplot(
                xVals= self.epochs - self.epochs[0],
                yVals= vals1,
                axRow= row
            )
            graph.add_twin_lineplot(
                xVals= self.epochs - self.epochs[0],
                yVals= vals2,
                twinAxisLabel = f"{coord}-" + axisLabel2,
                axRow= row
            )

        graph.set_axis_grid()

        graph.plot(
            show= show,
            save= save,
            path= self.runDir,
            fileName= name
        )

        graph.close()

    def plot_vs_other(
        self,
        other: orbitPlotter,
        save: bool= False,
        show: bool= False,
        selfLabel: str = 'Real Prop',
        name: str | None = COMPARISONPLOT,
        title: str = 'Difference Plot', 
        type: str = "pos",
        absolute: bool = False,
        coords: list[ str ] = [ "x", "y", "z" ]
    ):
        graph = graph_2d()
                
        graph.make_figs_axes( rows= len( coords ), cols= 1 )

        if absolute: title = 'Absolute ' + title
        graph.set_plot_title( title )

        graph.set_xAxis_labels( "Seconds Since Start [s]", 
                                axRow= len( coords ) - 1 )

        for row, coord in enumerate( coords ):

            valsSelf, axisLabel = self.get_coordinate_values( type, coord )
            valsOther, _ = other.get_coordinate_values( type, coord )

            # Finds matching epochs. 
            matchIndex = get_matched_epochs( 
                epochs1= self.epochs, epochs2= other.epochs )

            # Checks who's the bigger set of values. 
            if np.size( valsSelf ) >= np.size( valsOther ):
                if absolute: yVals = np.abs( 
                    valsSelf[ matchIndex ] - valsOther )
                else: yVals = valsSelf[ matchIndex ] - valsOther 
                
                xVals = other.epochs - other.epochs[ 0 ]
            else: 
                if absolute: yVals = np.abs( 
                    valsOther[ matchIndex ] - valsSelf )
                else: yVals = valsOther[ matchIndex ] - valsSelf 

                xVals = self.epochs - self.epochs[ 0 ]

            graph.set_yAxis_labels(
                axRow= row,
                yAxisLabel= f"{coord}-" + axisLabel
            )

            graph.add_lineplot(
                xVals= xVals,
                yVals= yVals,
                axRow= row,
                label= selfLabel
            )

        graph.set_axis_grid()
        graph.set_axis_legend()

        graph.plot(
            show= show,
            save= save,
            path= self.runDir,
            fileName= name
        )

        graph.close()
    




        