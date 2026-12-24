### External library imports.
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np

### Internal library imports. 
from src.bodies.bodies import spacecraft

### Tudat imports
from tudatpy.util import result2array

lineStyles = ["-", "--", "-.", ":"]
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']
markerStyles = ['.', '1', '+', 'X', 'P', '*']

def trajectory_plot_3d( 
        spacecrafts: list[spacecraft],
        stateHistoryArray: NDArray,
        title: str
 ):
    """
    Plots a set of positions for the given spacecraft dictionary list. Assumes
    that propagation has been performed and stateHistory is formatted correctly
    along with the spacecraft list. 
    Args:
        spacecrafts (list): list of spacecraft dictionaries. 
        stateHistory (dict): Dictionary whose keys are the timestamps of the propagation. Each key contains a flattenned numpy array of the states of each spacecraft at the given epoch, organized such that each set of 6 values corresponds to one spacecraft.
        title (str): Title of plot. 
    """

    # Define a 3D figure using pyplot
    fig = plt.figure(figsize=(6,6), dpi=125)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(title)

    for index, spacecraft in enumerate(spacecrafts):

        # Plot the positional state history
        ax.plot(stateHistoryArray[:, index*6+1], 
                stateHistoryArray[:, index*6+2], 
                stateHistoryArray[:, index*6+3], 
                label=spacecraft.name, 
                linestyle=lineStyles[index % len(lineStyles)])
        ax.scatter(0, 0, 0, label="Moon", marker='o', color='blue')

    # Add the legend and labels, then show the plot
    ax.legend()
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.set_aspect('equal')
    plt.show()

def generalized_plot_2d(
        title: str,
        yDict: dict,
        xDict: dict,
        xAxisLabel: str,
        yAxisLabel: str,
        yScale: str= 'linear',
        xScale: str= 'linear',
        save: bool= False,
        show: bool= False,
        path: str | None= None,
        name: str | None= None,
        secondaryAxisKeys: list = None, # type: ignore
        secondaryAxisLabel: str = None, # type: ignore
) -> tuple[ Figure, Axes ]:

    if path is None: 
        print( "WARNING: No path given, defaulting to local.")
        path = '/'
    if name is None:
        print( "WARNING: No name given, defaulting to 'plot.png'")
        name = 'plot.png'

    if secondaryAxisKeys is None:
        secondaryAxisKeys = []
    
    # Figure and axes initialization.
    fig = plt.figure(figsize=(6,6), dpi=125)
    ax = fig.add_subplot()
    ax.set_title(title)

    # Create secondary axis only if needed.
    ax2 = ax.twinx() if secondaryAxisKeys else None

    # Iterate through dictionary of data. 
    i = 0

    # Iterates through data dictionaries and plots.  
    for key, data in yDict.items():
        targetAx = ax2 if key in secondaryAxisKeys else ax
        assert isinstance( targetAx, Axes )
        targetAx.plot(
            xDict[key],
            data,
            label=key,
            linestyle=lineStyles[i % len(lineStyles)],
            color=colors[i % len(colors)]
        )
        i += 1

    # Add legend and axes. 
    ax.legend()
    ax.set_xlabel(xAxisLabel)
    ax.set_ylabel(yAxisLabel)
    # Scale axes. 
    ax.set_xscale(xScale)
    ax.set_yscale(yScale)
    # Secondary y-axis label if it exists. 
    if ax2 is not None:
        ax2.set_ylabel(secondaryAxisLabel)

    # Combine legends from both axes into one.
    lines, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines += lines2
        labels += labels2
    ax.legend(lines, labels)
    
    ax.grid()
    
    fig.tight_layout()

    if save: fig.savefig( fname= path + name )
    if show: plt.show()

    return fig, ax

class graph_2d():

    def __init__(
        self,
    ) -> None: 

        # Count for indexing linestyles, colors etc.
        self.plotCount = {}
        self.scatterCount = {}

    def make_figs_axes(
        self,
        rows: int= 1,
        cols: int= 1,
        figSize: tuple[ float, float ] = ( 18.0 , 9.0 )
    ) -> None:

        self.rowNum, self.colNum = rows, cols

        self.fig, self.axes = plt.subplots( 
            rows, cols, figsize= figSize, layout= "constrained" )

        if np.ndim( self.axes ) > 0:
            for row in range( rows ): 
                for col in range( cols ):
                    self.plotCount[ ( row, col ) ] = 0
                    self.scatterCount[ ( row, col ) ] = 0
        else: 
            self.plotCount[ (0,0) ] = 0
            self.scatterCount[ (0,0) ] = 0

    def check_row_col_index( self, axRow, axCol ) -> None:

        

        # If single plot, skip the check. 
        if np.ndim( self.axes ) == 0: return

        # If one-dimensional assumes only rows. # TODO: Check if correct. 
        elif np.ndim( self.axes ) == 1:
            if axRow > np.size( self.axes ) or axRow < 0: raise ValueError(
                f"Indexed row plot not available. Got {axRow}"
            )
            if axCol != 0: raise ValueError(
                f"Non-zero column indexed. Got {axCol}"
            )

        elif np.ndim( self.axes ) == 2:
            # If an array of axes checks row and columns. 
            if axRow > np.shape( self.axes )[0] or axRow < 0: 
                raise ValueError(
                    f"Indexed row plot not available. Got: { axRow }.\n"
                    f"Shape: { np.shape( self.axes ) }"
                )
            if axCol > np.shape( self.axes )[1] or axCol < 0: 
                raise ValueError(
                    f"Indexed row plot not available. Got: { axRow }.\n"
                    f"Shape: { np.shape( self.axes ) }"
                )

    def set_xAxis_labels(
        self,
        xAxisLabel: str,
        axRow: int= 0,
        axCol: int= 0,
        setAll: bool= False,
    ):
        self.check_row_col_index( axRow, axCol )

        if np.ndim( self.axes ) == 0:
            self.axes.set_xlabel( xAxisLabel )

        match np.ndim( self.axes ):
            case 1:
                if setAll:
                    for row in range( self.rowNum ):
                        self.axes[ row ].set_xlabel( xAxisLabel )
                else:
                    self.axes[ axRow ].set_xlabel( xAxisLabel )

            case 2:
                if setAll:
                    for row in range( self.rowNum ):
                        for col in range( self.colNum ):
                            self.axes[ row, col ].set_xlabel( xAxisLabel )
                else:
                    self.axes[ axRow, axCol ].set_xlabel( xAxisLabel )
            case _: pass    # Any exceptions should be caught before this.

    def set_yAxis_labels(
        self,
        yAxisLabel: str,
        axRow: int= 0,
        axCol: int= 0,
        setAll: bool= False,
    ):
        self.check_row_col_index( axRow, axCol )

        if np.ndim( self.axes ) == 0:
            self.axes.set_ylabel( yAxisLabel )

        match np.ndim( self.axes ):
            case 1:
                if setAll:
                    for row in range( self.rowNum ):
                        self.axes[ row ].set_ylabel( yAxisLabel )
                else:
                    self.axes[ axRow ].set_ylabel( yAxisLabel )

            case 2:
                if setAll:
                    for row in range( self.rowNum ):
                        for col in range( self.colNum ):
                            self.axes[ row, col ].set_ylabel( yAxisLabel )
                else:
                    self.axes[ axRow, axCol ].set_ylabel( yAxisLabel )
            case _: pass    # Any exceptions should be caught before this.

    def set_plot_title(
        self,
        plotTitle: str,
        axRow: int= 0,
        axCol: int= 0,
        setAll: bool= False,
    ):

        self.check_row_col_index( axRow, axCol )

        # If single plot sets as overall title.
        if np.ndim( self.axes ) == 0:
            self.fig.suptitle( plotTitle )

        match np.ndim( self.axes ):
            case 1:
                if setAll:
                    for row in range( self.rowNum ):
                        self.axes[ row ].set_title( plotTitle )
                else: self.axes[ axRow ].set_title( plotTitle )

            case 2:
                if setAll:
                    for row in range( self.rowNum ):
                        for col in range( self.colNum ):
                            self.axes[ row, col ].set_title( plotTitle )
                else: self.axes[ axRow, axCol ].set_title( plotTitle )
            case _: pass    # Any exceptions should be caught before this.

    def set_axis_scale(
        self,
        xScale: str= 'linear',
        yScale: str= 'linear',
        axRow: int= 0,
        axCol: int= 0,
        setAll: bool= False,
    ):
        self.check_row_col_index( axRow, axCol )

        if np.ndim( self.axes ) == 0:
            self.axes.set_xscale( xScale )
            self.axes.set_yscale( yScale )

        match np.ndim( self.axes ):
            case 1:
                if setAll:
                    for row in range( self.rowNum ):
                        self.axes[ row ].set_xscale( xScale )
                        self.axes[ row ].set_yscale( yScale )
                else:
                    self.axes[ axRow ].set_xscale( xScale )
                    self.axes[ axRow ].set_yscale( yScale )

            case 2:
                if setAll:
                    for row in range( self.rowNum ):
                        for col in range( self.colNum ):
                            self.axes[ row, col ].set_xscale( xScale )
                            self.axes[ row, col ].set_yscale( yScale )
                else:
                    self.axes[ axRow, axCol ].set_xscale( xScale )
                    self.axes[ axRow, axCol ].set_yscale( yScale )
            case _: pass    # Any exceptions should be caught before this.
    
    def set_axis_grid(
        self,
        axRow: int = 0,
        axCol: int = 0,
        setAll: bool = True,
    ):  
        self.check_row_col_index( axRow, axCol )

        if np.ndim( self.axes ) == 0:
            self.axes.grid()

        
        match np.ndim( self.axes ):
            case 1:
                if setAll:
                    for row in range( self.rowNum ):
                        self.axes[ row ].grid()
                else: self.axes[ axRow ].grid()

            case 2:
                if setAll:
                    for row in range( self.rowNum ):
                        for col in range( self.colNum ):
                            self.axes[ row, col ].grid()
                else: self.axes[ axRow, axCol ].grid()
            case _: pass    # Any exceptions should be caught before this. 
        
    def set_axis_legend(
        self,
        axRow: int= 0,
        axCol: int= 0,
        setAll: bool= False,
    ):

        self.check_row_col_index( axRow, axCol )

        if np.ndim( self.axes ) == 0:
            self.axes.legend()

        match np.ndim( self.axes ):
            case 0:
                return self.axes.twinx()
            case 1:
                if setAll:
                    for row in range( self.rowNum ):
                        self.axes[ row ].legend()
                else: self.axes[ axRow ].legend()

            case 2:
                if setAll:
                    for row in range( self.rowNum ):
                        for col in range( self.colNum ):
                            self.axes[ row, col ].legend()
                else: self.axes[ axRow, axCol ].legend()
            case _: pass    # Any exceptions should be caught before this.

    def get_axis_twin(
        self,
        axRow: int= 0,
        axCol: int= 0,
    ) -> Axes:  

        self.check_row_col_index( axRow, axCol )

        match np.ndim( self.axes ):
            case 0: 
                return self.axes.twinx()
            case 1: 
                return self.axes[ axRow ].twinx()
            case 2: 
                return self.axes[ axRow, axCol ].twinx()
            case _: raise ValueError(
                f"axes list has invalid dimensions."
            )

    def add_twin_lineplot(
        self,
        xVals: NDArray | list[ float ],
        yVals: NDArray | list[ float ],
        twinAxisLabel: str,
        label: str | None= None,
        axRow: int= 0,
        axCol: int= 0,
    ):
        match np.ndim( self.axes ):
            case 0: 
                axTwin = self.get_axis_twin()
                colorCount = self.scatterCount[( 0,0 )] + \
                    self.plotCount[( 0,0 )]
                axTwin.plot(
                    xVals,
                    yVals,
                    label= label,
                    linestyle= lineStyles[self.plotCount[( 0,0 )] % len(lineStyles)],
                    color= colors[colorCount % len(colors)]
                )

            case 1: 
                axTwin = self.get_axis_twin( axRow )
                # Color count
                colorCount = self.scatterCount[( axRow, axCol )] + \
                    self.plotCount[( axRow, axCol )]
                axTwin.plot(
                    xVals,
                    yVals,
                    label= label,
                    linestyle= lineStyles[
                        self.plotCount[(axRow, axCol)] % len(lineStyles)],
                    color= colors[ colorCount % len(colors)]
                )
            case 2: 
                axTwin = self.get_axis_twin( axRow, axCol )
                # Color count
                colorCount = self.scatterCount[( axRow, axCol )] + \
                    self.plotCount[( axRow, axCol )]
                axTwin.plot(
                    xVals,
                    yVals,
                    label= label,
                    linestyle= lineStyles[
                        self.plotCount[(axRow, axCol)] % len(lineStyles)],
                    color= colors[ colorCount % len(colors)]
                )

        axTwin.set_ylabel( twinAxisLabel )

        self.plotCount[(axRow, axCol)] += 1

    def add_lineplot(
        self,
        xVals: NDArray | list[ float ],
        yVals: NDArray | list[ float ],
        label: str | None= None,
        axRow: int= 0,
        axCol: int= 0,
    )-> None:
        self.check_row_col_index( axRow, axCol )

        match np.ndim( self.axes ):
            case 0: 
                # Sets row and col to zero for count. 
                axRow, axCol = 0, 0
                # Color count
                colorCount = self.scatterCount[( axRow, axCol)] + \
                    self.plotCount[( axRow, axCol )]
                self.axes.plot(
                    xVals,
                    yVals,
                    label= label,
                    linestyle= lineStyles[self.plotCount[(0,0)] % len(lineStyles)],
                    color= colors[colorCount % len(colors)]
                )
            case 1:
                # Color count
                colorCount = self.scatterCount[( axRow, axCol )] + \
                    self.plotCount[( axRow, axCol )]
                self.axes[ axRow ].plot(
                    xVals,
                    yVals,
                    label= label,
                    linestyle= lineStyles[
                        self.plotCount[(axRow, axCol)] % len(lineStyles)],
                    color= colors[ colorCount % len(colors)]
                )
            case 2:
                # Color count
                colorCount = self.scatterCount[( axRow, axCol)] + \
                    self.plotCount[( axRow, axCol )]
                self.axes[ axRow, axCol ].plot(
                    xVals,
                    yVals,
                    label= label,
                    linestyle= lineStyles[
                        self.plotCount[(axRow, axCol)] % len(lineStyles)],
                    color= colors[ colorCount % len(colors)]
                )
            case _: raise ValueError(
                f"Dimensions of axis set not valid: {np.ndim( self.axes )}"
            )

        self.plotCount[(axRow, axCol)] += 1

    def add_scatterplot(
        self,
        xVals: NDArray | list[ float ],
        yVals: NDArray | list[ float ],
        label: str | None= None,
        axRow: int= 0,
        axCol: int= 0,
    ) -> None:

        self.check_row_col_index( axRow, axCol )

        # Adds scatter plot to indicated subplot ( Overall if single plot )
        if np.ndim( self.axes ) == 0:
            # Sets row and col to zero for count. 
            axRow, axCol = 0, 0
            # Color count
            colorCount = self.scatterCount[( axRow, axCol)] + \
                self.plotCount[( axRow, axCol )]
            self.axes.scatter(
                xVals,
                yVals,
                label= label,
                marker= markerStyles[
                    self.scatterCount[( axRow, axCol)] % len(markerStyles)],
                color= colors[ colorCount % len(colors) ]
            )
        elif np.ndim( self.axes ) == 1:
            colorCount = self.scatterCount[( axRow, axCol)] + \
                self.plotCount[( axRow, axCol )]
            self.axes[ axRow ].scatter(
                xVals,
                yVals,
                label= label,
                marker= markerStyles[
                    self.scatterCount[(axRow, axCol)] % len(markerStyles)],
                color= colors[ colorCount % len(colors) ]
            )

        else:
            colorCount = self.scatterCount[( axRow, axCol)] + \
                self.plotCount[( axRow, axCol )]
            self.axes[ axRow, axCol ].scatter(
                xVals,
                yVals,
                label= label,
                marker= markerStyles[
                    self.scatterCount[(axRow, axCol)] % len(markerStyles)],
                color= colors[ colorCount % len(colors) ]
            )

        # Increase scatter plot count on that axis. 
        self.scatterCount[(axRow, axCol)] += 1


    def plot(
        self,
        show: bool= False,
        save: bool= False,
        path: str | None= None,
        fileName: str | None = None,
        dpi: float | str = 'figure'
    ):

        if save: 
            if path is None: raise ValueError(
                f"No save path given." )
            if fileName is None: raise ValueError(
                f"No filename given." )

            self.fig.savefig(
                fname= path + fileName,
                dpi= dpi
            )

        if show: plt.show()

    def close( self ) -> None: plt.close( self.fig )
