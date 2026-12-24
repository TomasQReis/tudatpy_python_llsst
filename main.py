### Local imports. 
from src.auxiliary.file_structure import *
from src.estimation.run_functions import *
from src.estimation.multiarc import *
from src.estimation.analysis import *
from src.environment.environment import LP150Q, GGRX420L
from src.observations.observation_class import get_obs_num

### External library imports.
import numpy as np
import os
import copy 


### Directories 
# Data directory. 
resultsDir  = "results/"
inputsDir   = 'inputs/'

if __name__ == "__main__":

    # Create day path. 
    dayPath = make_day_folder( path= 'results/' )
    # Create new set path. 

    # Read input file. 
    inputData = yamlInput.from_file( 'inputs/example_input.yaml' )

    realDeg = [ 20, 30, 40, 50 ]
    refStep = [ 5.0, 10.0, 20.0, 40.0 ]
    realStep = [ 1.0, 2.0, 5.0, 10.0 ]
    obsInterval = [ 5.0, 10.0, 20.0, 40.0 ]
    arcLens = np.array( [ 1 ] ) * 24*60**2

    

    for val2 in realDeg:
        newInput = copy.deepcopy( inputData )
        
        newInput.alter_data(
            value= val2,
            keys= ['env_properties', 'real_env', 'degree' ]
        )
        
        newInput.alter_data(
            value= val2,
            keys= ['env_properties', 'ref_env', 'degree' ]
        )
        newInput.alter_data(
            value= val2,
            keys= ['est_properties', 'est_degree' ]
        )
        
        
        """ newInput.alter_data(
            value= val,
            keys= [ 'obs_properties', 
                    {'obs_1':['interval', 'count_time']},
                    {'obs_2':['interval', 'count_time']},
                    {'obs_3':['interval', 'count_time']},
                    {'obs_4':['interval', 'count_time']} ]
        ) """

        

        ### Multiarc estimator. 
        if multi := False:
            estimator = multiArcEstimator(
                inputData= newInput,
                dayDir= dayPath,
                zerothEstimate= True,
                runDir= 'results/20261222/multiarc_006/',
            )


            estimator.run_multiarc_estimation( 
                maxIters= 3,
                minResidual= 1e-14,
                maxWorkers= 3 
            )


    runDir = 'results/20261224/multiarc_001/'
    degree = 10

    if tudat := False:
        ### Tudat estimation.
        estimatorTudat = setClass(
            resultsPath= 'results/',
            inputPath= 'inputs/example_input.yaml'
        )

        estimatorTudat.sweep()

    if corrPlot := False:
        plotter = correlationPlotter(
            runDir= 'results/20261216/multiarc_009/'
        )

        plotter.load_correlation()
        plotter.plot_harmonics_correlation_per_degree(
            corrKey= KEYHARMCOV,
            show= True
        )

    if plotAnom := False:

        mapper = gravAnomMapper( runDir, degree )

        mapper.load_data()
        mapper.map_difference( 
            difference= 'est', name= 'Estimated Anomaly Difference', show= True )
        mapper.map_error(
            difference= 'est', name= 'Estimated Anomaly Error', show= True )
        
    if plotRMS := False:

        plotter = harmonicsRmsPlotter(
            runDir = runDir )
        plotter.plot_multi_rms( 
            title= 'Per Degree RMS',
            xAxisLabel= 'Degrees',
            show= False,
            save= True )

    if plotObservation := False:

        plotter = observationPlotter( runDir= runDir )
        plotter.get_propagation( )
        plotter.plot_observation_density( 
            title= 'observation density', 
            degreeSlice= degree + 10 ,
            show= False )

    if plotAcceleration := False:
        plotter = orbitPlotter( runDir= runDir )

        plotter.get_propagation_results() 

        plotter.plot_acceleration_components(
            show= True
        )


