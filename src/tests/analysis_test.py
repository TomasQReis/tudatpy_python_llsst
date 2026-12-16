### LIBRARIES
import unittest
import numpy as np

### LOCAL
from src.estimation.analysis import correlationPlotter
from src.environment.harmonics_class import \
    get_coefficient_index, get_per_degree_index


### HELPERS
# NOTE: MADE BY AI.
def make_raw_names( degree: int ) -> list[ str ]:
    ''' Coefficient names in tudat (raw) order: all C first, then all S.

    Example: degree 3 ->
    ['C20','C21','C22','C30','C31','C32','C33','S21','S22','S31','S32','S33']
    '''
    names = []
    # Cosine block: Cn0 ... Cnn for every degree.
    for n in range( 2, degree + 1 ):
        for m in range( 0, n + 1 ):
            names.append( f'C{n}{m}' )
    # Sine block: Sn1 ... Snn for every degree.
    for n in range( 2, degree + 1 ):
        for m in range( 1, n + 1 ):
            names.append( f'S{n}{m}' )
    return names


# NOTE: MADE BY AI.
def make_per_degree_names( degree: int ) -> list[ str ]:
    ''' Coefficient names grouped per degree: C then S for each degree.

    Example: degree 3 ->
    ['C20','C21','C22','S21','S22','C30','C31','C32','C33','S31','S32','S33']
    '''
    names = []
    for n in range( 2, degree + 1 ):
        for m in range( 0, n + 1 ):
            names.append( f'C{n}{m}' )
        for m in range( 1, n + 1 ):
            names.append( f'S{n}{m}' )
    return names


# NOTE: MADE BY AI.
def make_index_matrix( size: int ) -> np.ndarray:
    ''' Square matrix where entry [i, j] = 1000*i + j, so every entry
    tells which raw row and column it came from.

    Example: size 2 -> [[0, 1], [1000, 1001]]
    '''
    rows = np.arange( size ).reshape( -1, 1 )
    cols = np.arange( size ).reshape( 1, -1 )
    matrix = 1000 * rows + cols
    return matrix


# NOTE: MADE BY AI.
def rearrange_per_degree( matrix: np.ndarray, degree: int ) -> np.ndarray:
    ''' Same rearrangement as plot_harmonics_correlation_per_degree. '''
    order, _ = get_per_degree_index( degree= degree )
    newMatrix = matrix[ np.ix_( order, order ) ]
    return newMatrix


### TESTS
class perDegreeRearrangementTests ( unittest.TestCase ):

    # NOTE: MADE BY AI.
    def test_order_matches_per_degree_names( self ):
        ''' Reordering raw names with the index gives per-degree names. '''
        for degree in [ 2, 3, 5, 10 ]:
            rawNames = make_raw_names( degree )
            order, _ = get_per_degree_index( degree )

            reorderedNames = []
            for idx in order:
                reorderedNames.append( rawNames[ idx ] )

            expectedNames = make_per_degree_names( degree )
            self.assertEqual( reorderedNames, expectedNames, f'degree {degree}' )

    # NOTE: MADE BY AI.
    def test_order_is_permutation( self ):
        ''' Every raw index appears exactly once: nothing lost or duplicated. '''
        for degree in [ 2, 3, 5, 10 ]:
            nCos, nSin = get_coefficient_index( degree )
            order, _ = get_per_degree_index( degree )

            sortedOrder = np.sort( order )
            expected = np.arange( nCos + nSin )
            np.testing.assert_array_equal( sortedOrder, expected )

    # NOTE: MADE BY AI.
    def test_matrix_rearranged_degree_2( self ):
        ''' Degree 2 by hand. Raw: C20 C21 C22 S21 S22 (already per-degree). '''
        matrix = make_index_matrix( 5 )

        newMatrix = rearrange_per_degree( matrix, degree= 2 )

        np.testing.assert_array_equal( newMatrix, matrix )

    # NOTE: MADE BY AI.
    def test_matrix_rearranged_degree_3( self ):
        ''' Degree 3 by hand.
        Raw:       C20 C21 C22 C30 C31 C32 C33 S21 S22 S31 S32 S33
        Per deg:   C20 C21 C22 S21 S22 C30 C31 C32 C33 S31 S32 S33
        Raw index:  0   1   2   7   8   3   4   5   6   9  10  11
        '''
        matrix = make_index_matrix( 12 )
        expectedOrder = [ 0, 1, 2, 7, 8, 3, 4, 5, 6, 9, 10, 11 ]

        newMatrix = rearrange_per_degree( matrix, degree= 3 )

        for newRow in range( 12 ):
            for newCol in range( 12 ):
                rawRow = expectedOrder[ newRow ]
                rawCol = expectedOrder[ newCol ]
                expectedValue = 1000 * rawRow + rawCol
                self.assertEqual( newMatrix[ newRow, newCol ], expectedValue )

    # NOTE: MADE BY AI.
    def test_named_entries_follow_rearrangement( self ):
        ''' A correlation between two named coefficients keeps its value
        after rearranging, just at a new position.
        Example (degree 3): corr(C30, S22) sits at raw [3, 8], per-degree [5, 4].
        '''
        degree = 3
        rawNames = make_raw_names( degree )
        perDegNames = make_per_degree_names( degree )
        matrix = make_index_matrix( len( rawNames ) )

        newMatrix = rearrange_per_degree( matrix, degree )

        for nameA in rawNames:
            for nameB in rawNames:
                rawValue = matrix[ rawNames.index( nameA ), rawNames.index( nameB ) ]
                newValue = newMatrix[ perDegNames.index( nameA ), perDegNames.index( nameB ) ]
                self.assertEqual( rawValue, newValue, f'{nameA}, {nameB}' )

    # NOTE: MADE BY AI.
    def test_rearranged_matrix_stays_symmetric( self ):
        ''' A symmetric correlation matrix stays symmetric with diagonal of ones. '''
        degree = 4
        nCos, nSin = get_coefficient_index( degree )
        size = nCos + nSin

        # Random symmetric matrix with unit diagonal.
        rng = np.random.default_rng( 0 )
        half = rng.uniform( -1, 1, ( size, size ) )
        corr = ( half + half.T ) / 2
        np.fill_diagonal( corr, 1.0 )

        newCorr = rearrange_per_degree( corr, degree )

        np.testing.assert_allclose( newCorr, newCorr.T )
        np.testing.assert_allclose( np.diag( newCorr ), 1.0 )

    # NOTE: MADE BY AI.
    def test_degree_starts( self ):
        ''' degreeStarts gives where each degree block begins per-degree.
        Degree 4: deg 2 at 0, deg 3 at 5 (2*2+1), deg 4 at 12 (5 + 2*3+1).
        '''
        _, degreeStarts = get_per_degree_index( 4 )

        self.assertEqual( degreeStarts, { 2: 0, 3: 5, 4: 12 } )


class harmonicTicksTests ( unittest.TestCase ):

    # NOTE: MADE BY AI.
    def setUp( self ):
        self.plotter = correlationPlotter( runDir= '' )

    # NOTE: MADE BY AI.
    def test_raw_ticks_degree_3( self ):
        ''' Raw ticks by hand (see docstring example). '''
        positions, labels = self.plotter.get_harmonic_ticks( degree= 3, fmt= 'raw' )

        self.assertEqual( positions, [ 0, 3, 7, 9 ] )
        self.assertEqual( labels, [ 'C2', 'C3', 'S2', 'S3' ] )

    # NOTE: MADE BY AI.
    def test_per_degree_ticks_degree_3( self ):
        ''' Per-degree ticks by hand (see docstring example). '''
        positions, labels = self.plotter.get_harmonic_ticks( degree= 3, fmt= 'per_deg' )

        self.assertEqual( positions, [ 0, 3, 5, 9 ] )
        self.assertEqual( labels, [ 'C2', 'S2', 'C3', 'S3' ] )

    # NOTE: MADE BY AI.
    def test_raw_ticks_point_to_first_coefficient( self ):
        ''' Each raw tick lands on Cn0 (for 'Cn') or Sn1 (for 'Sn'). '''
        for degree in [ 2, 3, 5, 10 ]:
            rawNames = make_raw_names( degree )
            positions, labels = self.plotter.get_harmonic_ticks( degree= degree, fmt= 'raw' )

            for position, label in zip( positions, labels ):
                if label.startswith( 'C' ):
                    expectedName = label + '0'
                else:
                    expectedName = label + '1'
                self.assertEqual( rawNames[ position ], expectedName, f'degree {degree}' )

    # NOTE: MADE BY AI.
    def test_per_degree_ticks_point_to_first_coefficient( self ):
        ''' Each per-degree tick lands on Cn0 / Sn1 of the REARRANGED matrix. '''
        for degree in [ 2, 3, 5, 10 ]:
            rawNames = make_raw_names( degree )
            order, _ = get_per_degree_index( degree )
            positions, labels = self.plotter.get_harmonic_ticks( degree= degree, fmt= 'per_deg' )

            for position, label in zip( positions, labels ):
                if label.startswith( 'C' ):
                    expectedName = label + '0'
                else:
                    expectedName = label + '1'
                # Name of the coefficient now sitting at this position.
                nameAtPosition = rawNames[ order[ position ] ]
                self.assertEqual( nameAtPosition, expectedName, f'degree {degree}' )

    # NOTE: MADE BY AI.
    def test_per_degree_ticks_match_degree_starts( self ):
        ''' 'Cn' ticks agree with degreeStarts from get_per_degree_index. '''
        degree = 6
        _, degreeStarts = get_per_degree_index( degree )
        positions, labels = self.plotter.get_harmonic_ticks( degree= degree, fmt= 'per_deg' )

        for position, label in zip( positions, labels ):
            if label.startswith( 'C' ):
                n = int( label[ 1: ] )
                self.assertEqual( position, degreeStarts[ n ] )

    # NOTE: MADE BY AI.
    def test_marked_degrees_list( self ):
        ''' Only the requested degrees get ticks. '''
        positions, labels = self.plotter.get_harmonic_ticks(
            degree= 5, fmt= 'raw', markedDegrees= [ 3, 5 ] )

        self.assertEqual( labels, [ 'C3', 'C5', 'S3', 'S5' ] )

    # NOTE: MADE BY AI.
    def test_marked_degrees_array( self ):
        ''' markedDegrees as a numpy array, as the type hint allows. '''
        positions, labels = self.plotter.get_harmonic_ticks(
            degree= 5, fmt= 'raw', markedDegrees= np.array( [ 3, 5 ] ) )

        self.assertEqual( labels, [ 'C3', 'C5', 'S3', 'S5' ] )

    # NOTE: MADE BY AI.
    def test_unknown_format_raises( self ):
        with self.assertRaises( ValueError ):
            self.plotter.get_harmonic_ticks( degree= 3, fmt= 'banana' )


if __name__ == '__main__':
    unittest.main()
