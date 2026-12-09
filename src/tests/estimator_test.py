### LIBRARIES
import unittest
import numpy as np

### TUDAT
from tudatpy.interface import spice

### LOCAL
from src.estimation.multiarc import multiArcEstimator
from src.estimation.run_functions import runClass

from src.environment.environment import GGRX420L, LP150Q
from src.environment.moon_environment import moonEnvironment
from src.bodies.roci_ab import rociA
from src.bodies.roci_ab import grazStation

### CODE
class multiArcEstimatorTests ( unittest.TestCase ):

    # Load kernels
    spice.load_standard_kernels()

    # Create test environments. 
    testRun = runClass(
        inputPath= 'src/tests/files/multiarc_tests/test_input.yaml',
        runPath= 'src/tests/files/multiarc_tests/',
        parameter= ['env_properties','ref_env','step'],
        value= 20.0,
        runNum= 1
    )        

    testRun.make_essentials()

    testRun.run_reality()
    testRun.run_observations()

    testRun.make_estimator()

    def test_initial_states( self ):

        estimator = multiArcEstimator(
            envRef= self.testRun.envRef,
            envReal= self.testRun.envReal,

            observationModelSettings= self.testRun.obsMerged.observationModelSettings,
            observationCollection= self.testRun.obsCollection
        )

        self.testRun.run_estimation()