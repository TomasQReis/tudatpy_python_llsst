import unittest
import tempfile

import numpy as np


### Tudat Imports 
from tudatpy.interface import spice
from tudatpy.util import result2array
from tudatpy.dynamics.propagation import MultiArcSimulationResults
import tudatpy.astro.element_conversion as element

### Local Imports
from src.bodies.ground_stations import grazStation
from src.auxiliary.math_functions import law_cosines_anomaly_spacing
from src.auxiliary.file_structure import REALGLOBAL

from src.environment.environment import GGRX420L, MAXSPAN, MINSPAN, LP150Q\
    ,convert_to_j2000, check_timespan_limit, check_arc_timespan_limit, load_spice
from src.environment.moon_environment import moonEnvironment
from src.environment.harmonics_class import harmonicsClass

from src.estimation.analysis import cartesian_to_spherical, get_position_index
from src.bodies.bodies import spacecraft


### HELPERS
# Test orbit: 50 km altitude, near-circular, polar.
TESTSMA = 1737.4e3 + 50e3       # [m]


# NOTE: MADE BY AI.
def make_test_spacecraft( name: str, trueAnomaly: float= 0.0 ) -> spacecraft:
    ''' Spacecraft on the test orbit. Keplerian elements given as a dict in
    SI units (m, rad), the same format the yaml input loader produces.

    Example: make_test_spacecraft( "satA" ) -> polar orbit at 50 km, true anomaly 0.
    '''
    keplerianElems = {
        'sma':       TESTSMA,
        'ecc':       0.001,
        'inc':       np.deg2rad( 90 ),
        'arg_pe':    0.0,
        'long_asc':  0.0,
        'true_anom': trueAnomaly,
    }
    testSpacecraft = spacecraft(
        name= name,
        mass= 313,
        keplerianElems= keplerianElems,     # type: ignore
    )
    return testSpacecraft


# NOTE: MADE BY AI.
def make_test_spacecraft_pair() -> list[ spacecraft ]:
    ''' Leader and follower on the test orbit, 150 km apart along track. '''
    anomalySpacing = law_cosines_anomaly_spacing(
        orbitRadius= TESTSMA,
        desiredSpacing= 150e3
    )
    leader   = make_test_spacecraft( "testSatA" )
    follower = make_test_spacecraft( "testSatB", trueAnomaly= anomalySpacing )
    return [ leader, follower ]


# NOTE: MADE BY AI.
def make_propagation_test_environment(
    simStartEpoch: float,
    simEndEpoch: float,
    timeStep: float,
    arcLength: float= 0.0,
    customHarmonicsFile: str= "",
    harmonicsMaxDegree: int= 5,
    ) -> moonEnvironment:
    ''' Level 3 Moon environment with the test spacecraft pair.
    arcLength = 0.0 gives a single arc. An empty customHarmonicsFile uses
    tudat's default Moon gravity field.
    '''
    customHarmonicsBool = customHarmonicsFile != ""

    environment = moonEnvironment(
        level= 3,
        simStartEpoch= simStartEpoch,   # type: ignore
        simEndEpoch= simEndEpoch,       # type: ignore
        timeStep= timeStep,             # type: ignore
        spacecrafts= make_test_spacecraft_pair(),
        groundStations= [ grazStation ],
        arcLength= arcLength,
        skipArcCheck= True,
        customHarmonicsBool= customHarmonicsBool,
        customHarmonicsFile= customHarmonicsFile,
        harmonicsMaxDegree= harmonicsMaxDegree,
    )
    return environment


# NOTE: MADE BY AI.
def make_harmonics_test_environment( customHarmonicsBool: bool ) -> moonEnvironment:
    ''' Short (1000 s) level 3 Moon environment with a single polar orbiter,
    using either the GGRX420L file or tudat's default Moon gravity field.
    '''
    testSpacecraft = make_test_spacecraft( "harmonicsTestSat" )

    if customHarmonicsBool:
        harmonicsFile = GGRX420L
    else:
        harmonicsFile = ""

    environment = moonEnvironment(
        level= 3,
        simStartEpoch= 0.0,             # type: ignore
        simEndEpoch= 1000.0,            # type: ignore
        timeStep= 10.0,                 # type: ignore
        spacecrafts= [ testSpacecraft ],
        groundStations= [ grazStation ],
        customHarmonicsBool= customHarmonicsBool,
        customHarmonicsFile= harmonicsFile,
        harmonicsMaxDegree= 40
    )
    # Builds the system of bodies (and gravity field) without propagating.
    environment.select_propagation_level()

    return environment


class environmentTests ( unittest.TestCase ):
    # Load kernels
    spice.load_standard_kernels()

    # NOTE: MADE BY AI.
    def test_spherical_harmonics_import_matches_file( self ):
        ''' Coefficients, mu and radius in the environment equal the file values.

        File layout (GGRX420L):
            4.902800126160000E+12, 0.1738000000000000E+07   <- mu, R
            2,0,-9.087974694316e-05,0.0                      <- n, m, Cnm, Snm
            ...
        '''
        environment = make_harmonics_test_environment( customHarmonicsBool= True )
        gravityField = environment.systemOfBodies.get( "Moon" ).gravity_field_model

        # Header: gravitational parameter and reference radius.
        with open( GGRX420L ) as file:
            headerValues = file.readline().split( ',' )
        fileGravityParameter = float( headerValues[ 0 ] )
        fileReferenceRadius  = float( headerValues[ 1 ] )

        self.assertEqual( gravityField.gravitational_parameter, fileGravityParameter )
        self.assertEqual( gravityField.reference_radius, fileReferenceRadius )

        # Coefficient rows: degree, order, cosine, sine.
        fileData = np.loadtxt( GGRX420L, delimiter= ',', skiprows= 1 )
        degrees  = fileData[ :, 0 ].astype( int )
        orders   = fileData[ :, 1 ].astype( int )
        fileCos  = fileData[ :, 2 ]
        fileSin  = fileData[ :, 3 ]

        # Environment coefficients at the same (n, m) positions.
        loadedCos = gravityField.cosine_coefficients[ degrees, orders ]
        loadedSin = gravityField.sine_coefficients[ degrees, orders ]

        np.testing.assert_array_equal( loadedCos, fileCos )
        np.testing.assert_array_equal( loadedSin, fileSin )

    # NOTE: MADE BY AI.
    def test_spherical_harmonics_import_used_in_propagation( self ):
        ''' Loaded field changes the propagation compared to tudat's default
        Moon field, but only slightly (both are GRAIL solutions).

        Default field: degree 200, mu = 4902800121846.8
        GGRX420L:      degree 420, mu = 4902800126160.0
        -> ~2 cm position difference after 1000 s (degree 40).
        '''
        environmentLoaded  = make_harmonics_test_environment( customHarmonicsBool= True )
        environmentDefault = make_harmonics_test_environment( customHarmonicsBool= False )

        # Fields are really different.
        loadedMu  = environmentLoaded.systemOfBodies.get( "Moon" ).gravitational_parameter
        defaultMu = environmentDefault.systemOfBodies.get( "Moon" ).gravitational_parameter
        self.assertNotEqual( loadedMu, defaultMu )

        # Propagate both.
        environmentLoaded.make_propagation_settings()
        environmentDefault.make_propagation_settings()
        resultsLoaded  = environmentLoaded.propagate_global()
        resultsDefault = environmentDefault.propagate_global()

        statesLoaded  = result2array( resultsLoaded.state_history )
        statesDefault = result2array( resultsDefault.state_history )

        # Same epochs.
        np.testing.assert_array_equal( statesLoaded[ :, 0 ], statesDefault[ :, 0 ] )

        # Largest position difference over the whole propagation [m].
        positionDifference = statesLoaded[ :, 1:4 ] - statesDefault[ :, 1:4 ]
        distances = np.linalg.norm( positionDifference, axis= 1 )
        maxDistance = np.max( distances )

        # Custom field was used (not silently replaced by the default)...
        self.assertGreater( maxDistance, 1e-3 )
        # ...and it is still a sensible lunar field.
        self.assertLess( maxDistance, 1.0 )

    def test_timespan_check ( self ):
        # Given as [Year, Month, Day, Hour, Minutes, Seconds]
        startDate       = [2000, 1, 1, 0, 0, 0]
        # First date, below limit. 
        endDate1        = [2000, 1, 1, 12, 0, 0]
        # Second date, above limit. 
        endDate2        = [2006, 1, 1, 0, 0, 0]
        # Third date, within limts. 
        endDate3        = [2003, 1, 1, 0, 0, 0]

        # Convert to seconds since J2000.
        startEpoch      = convert_to_j2000( startDate )
        endEpoch1       = convert_to_j2000( endDate1 )
        endEpoch2       = convert_to_j2000( endDate2 )
        endEpoch3       = convert_to_j2000( endDate3 )

        # Checks for expected behaviors.
        with self.assertRaises( RuntimeError ):
            check_timespan_limit( startEpoch, endEpoch1 )
            check_timespan_limit( startEpoch, endEpoch2 )
        self.assertTrue( check_timespan_limit( startEpoch, endEpoch3 ) ) 

    def test_arc_length_check ( self ):
        with self.assertRaises( RuntimeError ):
            # Longer arc than simulation timespan.
            check_arc_timespan_limit( MINSPAN + 100.0 , MINSPAN + 10.0 )
            # Shorter arc than minimum and maximums. 
            check_arc_timespan_limit( MAXSPAN + 1.0, MAXSPAN + 100.0 )
            check_arc_timespan_limit( MINSPAN - 1.0, MAXSPAN )
        # Checks if acceptable condition passes. 
        self.assertTrue( check_arc_timespan_limit ( MINSPAN + 1.0, MAXSPAN ) )


class propagationTests ( unittest.TestCase ):
    # Load kernels
    spice.load_standard_kernels()

    # NOTE: MADE BY AI.
    def test_multi_vs_single_arc_propagation ( self ):
        ''' Multi-arc started from the single-arc states at each arc start
        epoch reproduces the single-arc propagation.

        Arcs no longer hand their final state to the next arc
        (transfer_state_to_next_arc= False), so the arc initial states are
        taken from the single-arc run and imported.
        Example: 2 days, 12 h arcs -> 4 arcs starting at t0, t0+12h, ...
        '''
        simStartEpoch, simEndEpoch = load_spice(
            simStartDate= [2001, 1, 1, 0, 0, 0],
            simEndDate=   [2001, 1, 3, 0, 0, 0],
            skipTimespanCheck= True
        )
        timeStep  = 120.0
        arcLength = 12 * 60**2

        # Single arc.
        environmentSingleArc = make_propagation_test_environment(
            simStartEpoch, simEndEpoch, timeStep )
        environmentSingleArc.make_propagation_settings( dependentVariables= [] )
        singleArcResults = environmentSingleArc.propagate_global()
        singleArcStates  = result2array( singleArcResults.state_history )
        singleArcEpochs  = singleArcStates[ :, 0 ]

        # Multi-arc environment.
        environmentMultiArc = make_propagation_test_environment(
            simStartEpoch, simEndEpoch, timeStep, arcLength= arcLength )
        self.assertEqual( environmentMultiArc.arcNumber, 4 )

        # Single-arc state (without epoch column) at every arc start epoch.
        arcInitialStates = []
        for arcIdx in range( environmentMultiArc.arcNumber ):
            arcStartEpoch = environmentMultiArc.arcEpochs[ arcIdx ]
            rowIdx = np.flatnonzero( singleArcEpochs == arcStartEpoch )[ 0 ]
            arcInitialStates.append( singleArcStates[ rowIdx, 1: ] )
        arcInitialStates = np.array( arcInitialStates )

        # Multi-arc propagation from those states.
        environmentMultiArc.make_propagation_settings(
            dependentVariables= [],
            importInitialStates= True,
            initialStatesArray= arcInitialStates
        )
        multiArcResults = environmentMultiArc.propagate_global()

        # Each arc should equal the matching stretch of the single arc.
        for arcIdx, arcResults in enumerate( multiArcResults.single_arc_results ):
            arcStates = result2array( arcResults.state_history )
            arcEpochs = arcStates[ :, 0 ]

            matchingRows = np.isin( singleArcEpochs, arcEpochs )
            singleArcStretch = singleArcStates[ matchingRows, : ]

            np.testing.assert_array_equal( arcEpochs, singleArcStretch[ :, 0 ] )
            np.testing.assert_allclose( arcStates[ :, 1: ], singleArcStretch[ :, 1: ],
                                        rtol= 1e-12, err_msg= f'arc {arcIdx}' )

    # NOTE: MADE BY AI.
    def test_extract_initial_states ( self ):
        ''' get_initial_states returns, per arc, the first state without epoch.
        Shape: ( arcNumber, 6 * number of spacecraft ) -> ( 2, 12 ) here.
        '''
        simStartEpoch, simEndEpoch = load_spice(
            simStartDate= [2001, 1, 1, 0, 0, 0],
            simEndDate=   [2001, 1, 2, 0, 0, 0],
            skipTimespanCheck= True
        )
        environmentMultiArc = make_propagation_test_environment(
            simStartEpoch, simEndEpoch, timeStep= 120.0, arcLength= 12 * 60**2 )
        environmentMultiArc.make_propagation_settings( dependentVariables= [] )
        multiArcResults = environmentMultiArc.propagate_global()

        initialStates = environmentMultiArc.get_initial_states()

        self.assertEqual( initialStates.shape, ( 2, 12 ) )
        for arcIdx in range( environmentMultiArc.arcNumber ):
            arcStates = result2array( multiArcResults.single_arc_results[ arcIdx ].state_history )
            np.testing.assert_array_equal( initialStates[ arcIdx, : ], arcStates[ 0, 1: ] )

    # NOTE: MADE BY AI.
    def test_import_initial_states( self ):
        ''' Initial states imported from another environment are used as-is,
        even when the gravity field differs (default field -> LP150Q).
        '''
        simStartEpoch, simEndEpoch = load_spice(
            simStartDate= [2001, 1, 1, 0, 0, 0],
            simEndDate=   [2001, 1, 2, 0, 0, 0],
            skipTimespanCheck= True
        )
        timeStep  = 120.0
        arcLength = 12 * 60**2

        # Reality environment (default Moon field).
        environmentDefault = make_propagation_test_environment(
            simStartEpoch, simEndEpoch, timeStep, arcLength= arcLength )
        environmentDefault.make_propagation_settings(
            dependentVariables= [],
            keepEnvironment= True
        )
        environmentDefault.propagate_global()

        # First state of every arc, without epoch column.
        defaultInitialStates = []
        for arcStates in environmentDefault.get_states():
            defaultInitialStates.append( arcStates[ 0, 1: ] )
        defaultInitialStates = np.array( defaultInitialStates )

        # Estimation environment (LP150Q) starting from those states.
        environmentLP150Q = make_propagation_test_environment(
            simStartEpoch, simEndEpoch, timeStep, arcLength= arcLength,
            customHarmonicsFile= LP150Q )
        environmentLP150Q.make_propagation_settings(
            dependentVariables= [],
            importInitialStates= True,
            initialStatesArray= defaultInitialStates
        )
        environmentLP150Q.propagate_global()

        # Compare first states of every arc.
        for arcIdx, arcStates in enumerate( environmentLP150Q.get_states() ):
            np.testing.assert_array_equal( arcStates[ 0, 1: ], defaultInitialStates[ arcIdx ],
                                           err_msg= f'arc {arcIdx}' )

    # NOTE: MADE BY AI.
    def test_import_saved_harmonics( self ):
        ''' Harmonics saved to csv and loaded back give the same propagation.
        Flow: GGRX420L env -> harmonicsClass -> csv -> new env -> compare states.
        '''
        simStartEpoch = convert_to_j2000( [2001, 1, 1, 0, 0, 0] )
        simEndEpoch   = simStartEpoch + 1 * 60**2
        timeStep      = 120.0

        # Environment with harmonics from the original file.
        environmentDefault = make_propagation_test_environment(
            simStartEpoch, simEndEpoch, timeStep,
            customHarmonicsFile= GGRX420L, harmonicsMaxDegree= 10 )
        environmentDefault.make_propagation_settings( dependentVariables= [] )
        environmentDefault.propagate_global()
        statesDefault = environmentDefault.get_states()[ 0 ]

        with tempfile.TemporaryDirectory() as tempDir:
            # Extract and save harmonics.
            harmonicsDefault = harmonicsClass.from_environment( environment= environmentDefault )
            harmonicsDefault.save_coefficients(
                fileDir= tempDir + "/",
                fileName= "exported_harmonics.csv"
            )

            # Environment with the saved harmonics.
            environmentSaved = make_propagation_test_environment(
                simStartEpoch, simEndEpoch, timeStep,
                customHarmonicsFile= tempDir + "/exported_harmonics.csv",
                harmonicsMaxDegree= 10 )
            environmentSaved.make_propagation_settings( dependentVariables= [] )
            environmentSaved.propagate_global()
            statesSaved = environmentSaved.get_states()[ 0 ]

        np.testing.assert_allclose( statesDefault, statesSaved, rtol= 1e-15 )

    # NOTE: MADE BY AI.
    def test_import_saved_propagation( self ):
        ''' Multi-arc results saved with save_global_propagation and loaded
        back from binary give the same states for every arc.
        '''
        simStartEpoch = convert_to_j2000( [2001, 1, 1, 0, 0, 0] )
        simEndEpoch   = simStartEpoch + 1 * 60**2

        environmentDefault = make_propagation_test_environment(
            simStartEpoch, simEndEpoch, timeStep= 10.0, arcLength= 10 * 60,
            customHarmonicsFile= GGRX420L, harmonicsMaxDegree= 10 )
        environmentDefault.make_propagation_settings( dependentVariables= [] )
        environmentDefault.propagate_global()
        defaultArcResults = environmentDefault.propagationResults.single_arc_results

        with tempfile.TemporaryDirectory() as tempDir:
            # Save and load back.
            environmentDefault.save_global_propagation( fileDir= tempDir + "/" )
            loadedSimResults = MultiArcSimulationResults.load_from_binary(  # type: ignore
                path= tempDir + "/" + REALGLOBAL )

        self.assertIsInstance( loadedSimResults, MultiArcSimulationResults )
        loadedArcResults = loadedSimResults.single_arc_results
        self.assertEqual( len( loadedArcResults ), len( defaultArcResults ) )

        # Compare states arc by arc.
        for arcIdx in range( len( defaultArcResults ) ):
            defaultStates = result2array( defaultArcResults[ arcIdx ].state_history )
            loadedStates  = result2array( loadedArcResults[ arcIdx ].state_history )
            np.testing.assert_array_equal( defaultStates, loadedStates,
                                           err_msg= f'arc {arcIdx}' )


class analysisTest ( unittest.TestCase ):

    def test_cartesian_to_spherical( self ):

        # Test case. 
        positions = np.array( [ [ 1738e3,      0.0,    0.0 ],
                                [    0.0,   1738e3,    0.0 ],
                                [    0.0,      0.0, 1838e3 ],
                                [  -1e6,     -1e6,     0.0 ],
                                [  1e5,     -1e6,    300.0 ],
                                [  25600,     0.0,    10.0 ]  ] )

        localSpherical = cartesian_to_spherical( positions, degrees= False,
                                                lonRange360= False )
        localSphericalDeg = cartesian_to_spherical( positions, degrees= True,
                                                   lonRange360= False )

        for index, row in enumerate( positions[:] ):
            formatted = np.zeros(6)
            formatted[:3] = row

            # Target from tudatpy function. 
            targetSpherical = element.cartesian_to_spherical( formatted )[:3]

            # Compare
            np.testing.assert_allclose( localSpherical[index, :], targetSpherical,
                                        rtol= 1e-9 )

            # Degrees comparison
            targetSphericalDeg = targetSpherical
            targetSphericalDeg[1:] = np.rad2deg( targetSpherical[1:] )

            np.testing.assert_allclose( localSphericalDeg[index, :], targetSphericalDeg,
                                        rtol= 1e-9 )

    def test_get_position_index( self ):

        # Test case spherical positions.  
        lats = np.array( [ -18, -9, -6, 0, 10, 30, 36, 45 ])
        lons = np.array( [ 280, 240, 210, 180, 167, 160, 119, 90 ])
        latSlice = 30 
        lonSlice = 60

        # Desired results.
        latIdxDes = np.array( [ 2, 2, 2, 2, 3, 3, 4, 4 ])
        lonIdxDes = np.array( [ 4, 4, 3, 3, 2, 2, 1, 1 ])
        latNumDes = 6
        lonNumDes = 6

        latIdx, lonIdx, latNum, lonNum = get_position_index(
            lats, lons, latSlice, lonSlice
        )

        np.testing.assert_allclose( latIdx, latIdxDes )
        np.testing.assert_allclose( lonIdx, lonIdxDes )
        np.testing.assert_allclose( latNum, latNumDes )
        np.testing.assert_allclose( lonNum, lonNumDes )

    
        






