### OBSERVATION CLASS FILE ###
# This file defines the parent class for observations. 

### Library imports. 
from typing import Sequence
import numpy as np
import yaml

### Local imports.
from src.bodies.bodies import groundStation, body
from src.environment.environment import environmentClass, ARCBOUNDS
from src.auxiliary.file_structure import *

### Tudat imports. 
from tudatpy import estimation
from tudatpy.estimation.observations_setup import \
    random_noise, observations_wrapper
from tudatpy.estimation.observations_setup.observations_simulation_settings import \
    tabulated_simulation_settings, create_observation_simulators

from tudatpy.estimation.observations import \
    ObservationCollection, create_filtered_observation_collection
from tudatpy.estimation.observations.observations_processing import \
    observation_parser, observation_filter, ObservationFilterType

from tudatpy.estimation.observable_models_setup.model_settings import ObservableType, ObservationModelSettings
from tudatpy.estimation.observable_models_setup.links import LinkEndType





# Merges a list of observation classes.  
def merge_observations(
        observationList: list[ observationsClass ]
    ) -> observationsClass :
    """Merges separate observation classes into a single one."""

    # Empty list of merged attributes. 
    mergedLinkGroups        = []
    mergedObservationTypes  = []
    mergedLinkDefinitions   = []
    mergedModelSettings     = []
    mergedSimulatorSettings = []
    mergedIntervals         = []

    for observation in observationList:

        # Merges link groups.
        mergedLinkGroups.extend( observation.linkGroups )

        # Creates a list of observation types to match number of links.
        mergedObservationTypes.extend( 
            [ observation.observationType[0] ] * len( observation.linkDefinitions ) )

        # Merges link definitions.
        mergedLinkDefinitions.extend( observation.linkDefinitions )

        # Merges model and simulator settings and simulators. 
        mergedModelSettings.extend( observation.observationModelSettings )
        mergedSimulatorSettings.extend( observation.observationSimulatorSettings )

        # Merges intervals. 
        assert isinstance( observation.intervals, float )
        mergedIntervals.append( observation.intervals )

    # Initializes merged observations class. 
    mergedObservations = observationsClass(
        linkGroups= mergedLinkGroups,
        intervals= mergedIntervals,

        environment= observationList[0].environment,
        uniqueObservationType= False
    )

    # Overwrites observation type. 
    mergedObservations.observationType = mergedObservationTypes

    # Overwrites link definitions.
    mergedObservations.linkDefinitions = mergedLinkDefinitions

    # Overwrites simulator settings and model settings. 
    mergedObservations.observationModelSettings     = mergedModelSettings
    mergedObservations.observationSimulatorSettings = mergedSimulatorSettings

    # Creates simulator for merged observations.
    mergedObservations.make_simulator()

    # Outputs merged observations class. 
    return mergedObservations 

# Checks for ground station link ends. 
def check_ground_station ( linkEnd: body, linkEndType:LinkEndType, linkEndIds: dict ) -> dict:
    """Checks whether the link end is a ground station."""
    if isinstance( linkEnd, groundStation ):
        linkEndIds[ linkEndType ] = estimation.observable_models_setup.links.body_reference_point_link_end_id( 
            linkEnd.parentBody, linkEnd.name
        )
    else:
        linkEndIds[ linkEndType ] = estimation.observable_models_setup.links.body_origin_link_end_id( 
            linkEnd.name
        )
    return linkEndIds


def get_obs_num( obsPath: str ) -> int:
    """
    Returns the total number of observations in a binary observation
    collection file.
    Args:
        obsPath (str): path to the binary observation collection file.
    Returns:
        int: number of observations in the collection.
    """
    return int( np.size( ObservationCollection.load_from_binary(  # type: ignore
        obsPath ).get_observations() ) ) 



class observationsClass ():
    # Type of observation.
    observationType: list[ ObservableType ]

    def __init__(
        self,
        # TODO: Rework of observations class. 
        # Takes only real environment, links and sigma (as a default).
        # Offspring classes have their own unique attributes initialized 
        # like connection bands for doppler. 
        environment: environmentClass,
        linkGroups: Sequence[Sequence[body]],
        intervals: Sequence[ float ] | float,

        epochMargin: float= 1*60**2,
        noiseSigma: float= 0.0,
        weightSigma: float= 0.0,
        
        uniqueObservationType: bool= True,

        name: str= ""
        ) -> None:
        
        # Real environment attribute. 
        self.environment = environment
        # Sets interval between observations. 
        # TODO: This is a bad way to do this. Should have the possibility to 
        # choose an observation interval that differs from propagation. 
        self.intervals = intervals
        

        # Initiates observation times from single or list of observation intervals. 
        if uniqueObservationType:
            assert isinstance( intervals, float )
            self.times = np.arange(
                float( self.environment.simStartEpoch ) + epochMargin,
                step= intervals,
                stop= float( self.environment.simEndEpoch ) - epochMargin
            )
        else: 
            assert isinstance( intervals, Sequence )
            # Empty list of observation times. 
            self.times = []
            # Array of times for each observable. 
            for interval in intervals:
                self.times.append( np.arange(
                float( self.environment.simStartEpoch ) + epochMargin,
                step= interval,
                stop= float( self.environment.simEndEpoch ) - epochMargin
            ) )
        
        self.linkGroups = linkGroups
        self.noiseSigma = noiseSigma
        self.weightSigma = weightSigma              # Differs from noise. 

        self.name       = name
        self.uniqueObservationType = uniqueObservationType

        # Empty list of simulator settings. 
        self.observationSimulatorSettings = []
        
    def initial_setup( self ):

        # Initializes the observation object. 
        self.make_link_definitions()
        self.make_model_settings()
        self.make_simulation_settings()
        self.make_simulator_settings_noise()
         
    def make_link_definitions( self ) -> None:

        # Emtpy link end IDs dictionary. 
        linkEndIds = dict()
        # Empty link definition list.
        linkDefinitions = []

        # Iterates through lists of link Ends (groups). 
        for groupIndex in range( len( self.linkGroups ) ):
            
            # Checks number of link ends.
            if len( self.linkGroups[groupIndex] ) > 2:
                # Sets transmitter.
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][0],
                    linkEndType= LinkEndType.transmitter,
                    linkEndIds= linkEndIds
                ) 
                # Sets intermediate ends as retransmitters. 
                for retransmitterLinks in self.linkGroups[groupIndex][1:-1]:
                    linkEndIds = check_ground_station(
                        linkEnd= retransmitterLinks,
                        linkEndType= LinkEndType.retransmitter,
                        linkEndIds= linkEndIds
                    )
                # Sets receiver. 
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][-1],
                    linkEndType= LinkEndType.receiver,
                    linkEndIds= linkEndIds
                )
            else: # Sets link end Ids for a one-way link.
                # Sets transmitter.
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][0],
                    linkEndType= LinkEndType.transmitter,
                    linkEndIds= linkEndIds
                )
                # Sets receiver. 
                linkEndIds = check_ground_station(
                    linkEnd= self.linkGroups[groupIndex][-1],
                    linkEndType= LinkEndType.receiver,
                    linkEndIds= linkEndIds
                )
                
            # Link definition list. 
            linkDefinitions.append( estimation.observable_models_setup.links.link_definition( linkEndIds ) )

        self.linkEndIds       = linkEndIds

        self.linkDefinitions    = linkDefinitions

    # Defined for each different observation model. 
    def make_model_settings( self ) -> None: 

        # Generalized observation model settings. 
        self.observationModelSettings : Sequence[ObservationModelSettings]

    # Makes observations simulator.
    def make_simulator( self ): 

        # Create observational simulator. 
        self.observationSimulator = create_observation_simulators(
            observation_settings= self.observationModelSettings,
            bodies= self.environment.systemOfBodies
        )

    # Makes observation simulation settings. Needs observation model settings. 
    def make_simulation_settings( self ):

        # Empty light time corrections settings. 
        # NOTE: As of now unused. 
        lightTimeCorrectionSettings = []
    
        # Adds tabulated observation simulator settings for each link.
        if len( self.observationType ) > 1:
            for typeIndex, linkDefinition in enumerate( self.linkDefinitions ):
                self.observationSimulatorSettings.append( tabulated_simulation_settings(
                    observable_type= self.observationType[typeIndex],
                    link_ends= linkDefinition,
                    simulation_times= self.times[ typeIndex ], # type: ignore (Float == time)
                    )
                )
        else:
            for linkDefinition in self.linkDefinitions:
                
                self.observationSimulatorSettings.append( tabulated_simulation_settings(
                    observable_type= self.observationType[0],
                    link_ends= linkDefinition,
                    simulation_times= self.times, # type: ignore (Float == time)
                    )
                )

    # Adds observation noise settings. 
    def make_simulator_settings_noise( self ):

        # Iterates through simulator settings and adds noise to matching observation types.
        # NOTE: This only works for isolated observations. In merged observations
        # there will be issues if multiple observationTypes are present. 
        for currentLinkDefinition in self.linkDefinitions:
            if self.noiseSigma > 0:
                random_noise.add_gaussian_noise_to_observable_for_link_ends(
                    observation_simulation_settings_list= self.observationSimulatorSettings,
                    noise_amplitude= self.noiseSigma,
                    observable_type= self.observationType[0],
                    link_definition= currentLinkDefinition
                )
            else: pass

    # Sets ancillary settings. 
    def make_simulator_settings_ancillary(
        self,
        ancillarySettings
    ) -> None: 

        # Sweeps through types and adds ancillary to matching settings. 
        for settings in self.observationSimulatorSettings:
            settings.ancillary_settings = ancillarySettings

    # Simulates observations. 
    def simulate_observation( self ) -> ObservationCollection:
        """Simulates observations provided simulator and its settings have been
        previously created."""

        self.obsCollection = observations_wrapper.simulate_observations(
            simulation_settings= self.observationSimulatorSettings,
            observation_simulators= self.observationSimulator,
            bodies= self.environment.systemOfBodies
        )

        return self.obsCollection

    # Set new noise sigma.
    def set_noise_sigma( self, noiseSigma: float ): 
        # Sets new value.
        self.noiseSigma = noiseSigma

        # Re-sets simulator noise settings. 
        self.make_simulator_settings_noise() 

    # Save observations. 
    def save_global_observations( self, fileDir: str ):
        ''' Saves the observation collection (self.obsCollection) to a binary
        file at fileDir + fileName.

        Args:
            fileDir (str): Directory to save into, ending in '/'.
            fileName (str): Name of the output file.
        '''

        # Save global collection to file. 
        self.obsCollection.save_to_binary( # type: ignore
            path= fileDir + OBSARC
        )

    def save_single_arc_observations( 
        self, 
        arcDir: str, 
        lightTimeMargin: float= 0.0 
        ):
        """Saves the observations that fall within a single arc to a binary file.

        Reads the arc's [start epoch, end epoch] from the ARCBOUNDS file in arcDir
        (written by save_single_arc_propagation), keeps only the observations
        inside those time bounds, and saves them to arcDir + ARCOBSERVATIONS
        using the tudat binary format.

        Args:
            arcDir: Directory of the arc, containing the ARCBOUNDS file. Must end
                with a path separator, e.g. 'outputs/arc_0/'.
        """

        # Import arc time bounds.
        arcBounds = np.loadtxt(
            fname= arcDir + ARCBOUNDS
        )

        filter = observation_filter( 
            filter_type= ObservationFilterType.time_bounds_filtering,
            first_filter_value= arcBounds[0] + lightTimeMargin,
            second_filter_value= arcBounds[1] - lightTimeMargin,
            use_opposite_condition= True
        ) 

        # Get observation collection for arc.
        arcObservations = create_filtered_observation_collection(
            original_observation_collection= self.obsCollection,
            observation_filter= filter
        )
        
        # Save to binary. 
        arcObservations.save_to_binary(  # type: ignore
            path= arcDir + OBSARC 
        )


    def save_per_arc_observations( 
            self, 
            runDir: str, 
            lightTimeMargin: float= 0.0 
        ):

        if self.environment.arcNumber == 1:
            arcDir = make_folder( 
                path= runDir + ARCSFOLDER, prefix= ARCPREFIX, number= 0 )

            self.save_global_observations( arcDir )
        else: 
            for arcNum in range( self.environment.arcNumber ):
            
                arcDir = make_folder( 
                    path= runDir + ARCSFOLDER, prefix= ARCPREFIX, number= arcNum )

                self.save_single_arc_observations( 
                    arcDir= arcDir, 
                    lightTimeMargin= lightTimeMargin 
                    )


    # Returns array of observation values and epochs. 
    def get_observations( 
        self,
        observableTypeVector: Sequence[ ObservableType ]= [],
        transmitterVector: list[ body ] = [] ):

        """Extracts observations from the observations collections. Returns a 
        tuple with the values and epochs (In SI relative to observation type).

        Args:
        - self (self)
        - obsevableTypeVector (list[ObservableType]): Optional input for vector 
        of observable types to extract observations from.

        Returns:
        - values (list[NDArray]): List of values of the observations.
        - epochs (list[list[float]]): List of epochs of the observations."""

        # Uses input type vector if passed.
        if observableTypeVector:
            # Observable parser.
            parser = observation_parser(
                observable_type_vector= observableTypeVector )
        else:
            parser = observation_parser( 
                observable_type_vector= self.observationType )
        
        # Extracts observation values and epochs. 
        listOfValues, listOfEpochs = self.obsCollection.get_observations_and_times(
            parser
        )

        return listOfValues, listOfEpochs
    


        
            
        

        

        

