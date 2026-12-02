import unittest

import numpy as np


### Tudat Imports 
from tudatpy.interface import spice
from tudatpy.util import result2array
from tudatpy.dynamics.propagation import MultiArcSimulationResults
import tudatpy.astro.element_conversion as element

### Local Imports
from src.bodies.roci_ab import rociA, rociB
from src.bodies.ground_stations import grazStation

from src.environment.environment import GGRX1200L, MAXSPAN, MINSPAN, LP150Q, GGRX1200A\
    ,convert_to_j2000, check_timespan_limit, check_arc_timespan_limit, load_spice
from src.environment.moon_environment import moonEnvironment
from src.environment.harmonics_class import harmonicsClass

from src.estimation.analysis import cartesian_to_spherical, get_position_index

class environmentTests ( unittest.TestCase ):
    # Load kernels
    spice.load_standard_kernels()

    def test_spherical_harmonics_import( self ):
        
        simStartEpoch   = 0.0
        simEndEpoch     = 1000.0 

        # Choose list of spacecraft for simulation. 
        spacecrafts = [ rociA ]

        environmentLoadedHarmonics = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= 10.0,                 # type: ignore
            spacecrafts= spacecrafts,
            customHarmonicsBool= True,
            customHarmonicsFile= GGRX1200L,
            harmonicsMaxDegree= 40
        )
    
        environmentDefaultHarmonics = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= 10.0,                 # type: ignore
            spacecrafts= spacecrafts,
            customHarmonicsBool= False,
            harmonicsMaxDegree= 40
        )

        environmentLoadedHarmonics.make_propagation_settings( )
        environmentDefaultHarmonics.make_propagation_settings( )

        stateHistoryLoaded = environmentLoadedHarmonics.propagate()
        stateHistoryDefault = environmentDefaultHarmonics.propagate()
    
        stateArrayLoaded = result2array(stateHistoryLoaded.state_history)
        stateArrayDefault = result2array(stateHistoryDefault.state_history)
    
        self.assertEqual( stateArrayLoaded.all(), stateArrayDefault.all() )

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

    def test_multi_vs_single_arc_propagation ( self ):
        # Given as [Year, Month, Day]
        simStartDate    = [2001, 1, 1, 0, 0, 0]
        simEndDate      = [2001, 1, 3, 0, 0, 0]
    
        # Propagation time step size. 
        propTimeStep = 120.0     # [s]
    
        # Arc Length. 
        arcLength = 12 * 60**2 # 24hrs
        # Single Arc. 
        arcLength0 = 0.0
    
        # Load SPICE kernels and return J2000 formatted epochs. 
        simStartEpoch, simEndEpoch = load_spice( 
            simStartDate= simStartDate, simEndDate= simEndDate,
            skipTimespanCheck= True
            )
    
        # Choose list of spacecraft for simulation. 
        spacecrafts = [ rociA, rociB ]
    
        # Choose list of ground stations for simulation.
        groundStations = [ grazStation ]
    
    
        # Reference degree. 
        referenceDegree = 5
    
        environmentSingleArc = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= propTimeStep,         # type: ignore
            spacecrafts= spacecrafts,
            groundStations= groundStations,
            customHarmonicsBool= False,
            harmonicsMaxDegree= referenceDegree,
        )
        environmentMultiArc = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= propTimeStep,         # type: ignore
            spacecrafts= spacecrafts,
            groundStations= groundStations,
            customHarmonicsBool= False,
            harmonicsMaxDegree= referenceDegree
        )
    
        environmentSingleArc.make_propagation_settings()
        environmentMultiArc.make_propagation_settings()

    
        environmentSingleArc.make_propagation_settings( 
            arcTimeLength= arcLength0,
            skipArcCheck= True )
        environmentMultiArc.make_propagation_settings(
            arcTimeLength= arcLength,
            skipArcCheck= True
        )
        # Propagates single and multi-arc environments. 
        singleArcResults = environmentSingleArc.propagate()
        multiArcResults = environmentMultiArc.propagate()
    
        # Extracts reference propagation results. 
        multiArcResults = multiArcResults.single_arc_results

        multiArcXCoordinates = np.array( [] )

        lastArc = len(multiArcResults) - 1
        for i in range( len( multiArcResults ) ):
            arcStateArray = result2array( multiArcResults[i].state_history )
            # Extracts X-coordinates from single arc. 
            xCoordinates = arcStateArray[:,1]
            # Concatenates individual arc results.
            if i == lastArc:
                multiArcXCoordinates = np.concat( (multiArcXCoordinates, xCoordinates) )
            else: 
                multiArcXCoordinates = np.concat( (multiArcXCoordinates, xCoordinates[:-1]) )
    
        # Single arc results should match. 
        singleArcResultsArray = result2array( singleArcResults.state_history )
        # Extracts X-coordinates. 
        singleArcXCoordinates = singleArcResultsArray[:,1]

        # Should be equal (or as close as it gets). 
        np.testing.assert_allclose( singleArcXCoordinates, multiArcXCoordinates,
                                    rtol= 1e-14 )

    def test_extract_initial_states ( self ):
        # Given as [Year, Month, Day]
                simStartDate    = [2001, 1, 1, 0, 0, 0]
                simEndDate      = [2001, 1, 2, 0, 0, 0]
            
                # Propagation time step size. 
                propTimeStep = 120.0     # [s]
            
                # Arc Length. 
                arcLength = 12 * 60**2 # 24hrs
            
                # Load SPICE kernels and return J2000 formatted epochs. 
                simStartEpoch, simEndEpoch = load_spice( 
                    simStartDate= simStartDate, simEndDate= simEndDate,
                    skipTimespanCheck= True
                    )
            
                # Choose list of spacecraft for simulation. 
                spacecrafts = [ rociA, rociB ]
            
                # Choose list of ground stations for simulation.
                groundStations = [ grazStation ]
            
            
                # Reference degree. 
                referenceDegree = 5

                environmentMultiArc = moonEnvironment(
                    level= 3,
                    simStartEpoch= simStartEpoch,   # type: ignore
                    simEndEpoch= simEndEpoch,       # type: ignore
                    timeStep= propTimeStep,         # type: ignore
                    spacecrafts= spacecrafts,
                    groundStations= groundStations,
                    customHarmonicsBool= False,
                    customHarmonicsFile= LP150Q,
                    harmonicsMaxDegree= referenceDegree
                )
            

                environmentMultiArc.make_propagation_settings()
        
                environmentMultiArc.make_propagation_settings(
                    arcTimeLength= arcLength,
                    skipArcCheck= True
                )
                # Propagates environment. 
                multiArcResults = environmentMultiArc.propagate()

                # Extracts states. 
                initialStates = environmentMultiArc.get_initial_states()

                for arcIdx in range( environmentMultiArc.arcNumber ):
                    # Extract arc states. 
                    arcStates = result2array( multiArcResults.single_arc_results[arcIdx].state_history )
                    # Compare with extracted initial states. 
                    np.testing.assert_allclose( initialStates[arcIdx,:], arcStates[0,1:],
                                                rtol= 1e-14 )
                
    def test_import_initial_states( self ):
        # Propagation start and end dates. 
        #
        # Given as [Year, Month, Day]
        simStartDate    = [2001, 1, 1, 0, 0, 0]
        simEndDate      = [2001, 1, 2, 0, 0, 0]
    
        # Propagation time step size. 
        propTimeStep = 120.0     # [s]
    
        # Arc Length. 
        arcLength = 12 * 60**2 # 12hrs
    
        # Load SPICE kernels and return J2000 formatted epochs. 
        simStartEpoch, simEndEpoch = load_spice( 
            simStartDate= simStartDate, simEndDate= simEndDate,
            skipTimespanCheck= True
            )
    
        # Choose list of spacecraft for simulation. 
        spacecrafts = [ rociA, rociB ]
    
        # Choose list of ground stations for simulation.
        groundStations = [ grazStation ]
    
    
        # Reference degree. 
        referenceDegree = 5
    
        # Reality environment. 
        environmentDefault = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= propTimeStep,         # type: ignore
            spacecrafts= spacecrafts,
            groundStations= groundStations,
            customHarmonicsBool= False,
            harmonicsMaxDegree= referenceDegree,
        )
        environmentDefault.make_propagation_settings( 
            arcTimeLength= arcLength,
            skipArcCheck= True,
            dependentVariables= [],
            keepEnvironment= True 
        )
        environmentDefault.propagate()
    
        # Estimation Environment. 
        environmentLP150Q = moonEnvironment(
                level= 3,
                simStartEpoch= simStartEpoch,   # type: ignore
                simEndEpoch= simEndEpoch,       # type: ignore
                timeStep= propTimeStep,         # type: ignore
        
                spacecrafts= spacecrafts,
                groundStations= groundStations,
        
                customHarmonicsBool= True,
                customHarmonicsFile= LP150Q,
                harmonicsMaxDegree= referenceDegree,
        )
        environmentLP150Q.make_propagation_settings(
            arcTimeLength= arcLength,
            skipArcCheck= True,
            dependentVariables= [],
            keepEnvironment= False,

            importInitialStates= True,
            initialStatesArray= environmentDefault.get_initial_states()
        )
        environmentLP150Q.propagate()

        self.assertEqual ( environmentDefault.get_initial_states().all(),
                           environmentLP150Q.get_initial_states().all() )
        np.testing.assert_allclose( environmentDefault.get_initial_states(), 
            environmentLP150Q.get_initial_states(), rtol= 1e-14 )

    def test_import_saved_harmonics( self ):
        # Given as [Year, Month, Day]
        simStartDate    = [2001, 1, 1, 0, 0, 0]
        simDuration     = 1*60**2
        simStartEpoch   = convert_to_j2000( simStartDate )
        simEndEpoch     = simStartEpoch + simDuration
    
        # Propagation time step size. 
        propTimeStep = 120.0     # [s]s

        # Default Environment. 
        environmentDefault = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= propTimeStep,         # type: ignore

            spacecrafts= [rociA],
            groundStations= [],

            customHarmonicsBool= True,
            customHarmonicsFile= GGRX1200A,
            harmonicsMaxDegree= 10,
        )
        environmentDefault.make_propagation_settings( 
                    skipArcCheck= True,
                    dependentVariables= []
        )
        environmentDefault.propagate() 
        # Extract harmonics from default environment. 
        harmonicsDefault = harmonicsClass.make_from_environment(
            environment= environmentDefault
        )
        # Save extracted harmonics.
        harmonicsDefault.save_coefficients(
            fileDir= "src/tests/",
            fileName= "exported_harmonics.csv"
        )

        # Extracts states from default environment. 
        statesDefault = environmentDefault.get_states()

        # Saved harmonics environment. 
        environmentSaved = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= propTimeStep,         # type: ignore

            spacecrafts= [rociA],
            groundStations= [],

            customHarmonicsBool= True,
            customHarmonicsFile= "src/tests/exported_harmonics.csv",
            harmonicsMaxDegree= 10,
        )
        environmentSaved.make_propagation_settings( 
            skipArcCheck= True,
            dependentVariables= []
        )
        # Propagate.
        environmentSaved.propagate()
        # Extract states.
        statesSaved = environmentSaved.get_states()

        # Compare states.
        np.testing.assert_allclose( statesDefault, statesSaved, rtol= 1e-16 )

    def test_import_saved_propagation( self ):
        ### Normal propagation process.
        # Given as [Year, Month, Day]
        simStartDate    = [2001, 1, 1, 0, 0, 0]
        simDuration     = 1*60**2
        simStartEpoch   = convert_to_j2000( simStartDate )
        simEndEpoch     = simStartEpoch + simDuration
        simArcLength    = 10*60
    
        # Propagation time step size. 
        propTimeStep = 10.0     # [s]s

        # Default Environment. 
        environmentDefault = moonEnvironment(
            level= 3,
            simStartEpoch= simStartEpoch,   # type: ignore
            simEndEpoch= simEndEpoch,       # type: ignore
            timeStep= propTimeStep,         # type: ignore

            spacecrafts= [rociA],
            groundStations= [],

            customHarmonicsBool= True,
            customHarmonicsFile= GGRX1200A,
            harmonicsMaxDegree= 10,
        )
        environmentDefault.make_propagation_settings( 
            arcTimeLength= simArcLength,
            skipArcCheck= True,
            dependentVariables= []
        )
        environmentDefault.propagate() 

        # Directories and filename
        fileDir = "src/tests/files/"
        fileName = "test_propagation_save"

        # Save propagation.
        environmentDefault.save_propagation(
            fileDir= fileDir,
            fileName= fileName
        )

        # Extract default arc results. 
        defaultArcResults = environmentDefault.propagationResults.single_arc_results

        # Load propagation.
        loadedSimResults = MultiArcSimulationResults.load_from_binary( path= fileDir + fileName ) # type: ignore
        assert isinstance( loadedSimResults, MultiArcSimulationResults )
        loadedArcResults = loadedSimResults.single_arc_results

        

        # Compare states
        for defaultArc, loadedArc in zip( defaultArcResults, loadedArcResults ): # type: ignore
            
            defaultState = result2array( defaultArc.state_history )
            loadedState = result2array( loadedArc.state_history )

            np.testing.assert_allclose( defaultState, loadedState, rtol= 1e-15 )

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

    
        






