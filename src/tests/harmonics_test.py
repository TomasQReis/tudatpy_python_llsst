### LIBRARIES
import unittest
import numpy as np

### LOCAL
from src.environment.harmonics_class import harmonicsClass
from src.estimation.estimator_class import get_coefficient_index


### HELPERS
# NOTE: MADE BY AI.
def make_test_harmonics(
    degree: int,
    cosStart: float,
    sinStart: float,
    gravityParameter: float= 4.9e12,
    referenceRadius: float= 1.738e6,
    ) -> harmonicsClass:
    ''' Builds a harmonicsClass with simple, easy-to-check coefficients.
    The coefficients count up from the given start value in steps of 1.

    Example: degree 2, cosStart= 10.0 -> cosCoeffs = [10, 11, 12].
    '''
    # Number of coefficients for this degree.
    cosNum, sinNum = get_coefficient_index( degree )

    # Coefficients counting up from the start value.
    cosCoeffs = cosStart + np.arange( cosNum, dtype= float )
    sinCoeffs = sinStart + np.arange( sinNum, dtype= float )

    harmonics = harmonicsClass(
        cosCoeffs= cosCoeffs,
        sinCoeffs= sinCoeffs,
        gravityParameter= gravityParameter,
        referenceRadius= referenceRadius,
        harmonicsDegree= degree,
    )
    return harmonics


### TESTS
class fromDifferenceTests ( unittest.TestCase ):

    # NOTE: MADE BY AI.
    def test_same_degree( self ):
        ''' Same degree: plain element-wise difference. '''
        selfHarms = make_test_harmonics( degree= 3, cosStart= 10.0, sinStart= 20.0 )
        otherHarms = make_test_harmonics( degree= 3, cosStart= 1.0, sinStart= 5.0 )

        result = selfHarms.from_difference( otherHarms )

        # Every coefficient differs by the start offset.
        expectedCos = np.full( 7, 9.0 )
        expectedSin = np.full( 5, 15.0 )

        np.testing.assert_allclose( result.cosCoeffs, expectedCos )
        np.testing.assert_allclose( result.sinCoeffs, expectedSin )
        self.assertEqual( result.harmonicsDegree, 3 )

    # NOTE: MADE BY AI.
    def test_self_lower_degree( self ):
        ''' Self has lower degree: other is truncated to self's degree. '''
        selfHarms = make_test_harmonics( degree= 2, cosStart= 10.0, sinStart= 20.0 )
        otherHarms = make_test_harmonics( degree= 4, cosStart= 1.0, sinStart= 5.0 )

        result = selfHarms.from_difference( otherHarms )

        # Degree 2 has 3 cosine and 2 sine coefficients.
        expectedCos = np.array( [ 10.0, 11.0, 12.0 ] ) - np.array( [ 1.0, 2.0, 3.0 ] )
        expectedSin = np.array( [ 20.0, 21.0 ] ) - np.array( [ 5.0, 6.0 ] )

        np.testing.assert_allclose( result.cosCoeffs, expectedCos )
        np.testing.assert_allclose( result.sinCoeffs, expectedSin )
        self.assertEqual( result.harmonicsDegree, 2 )

    # NOTE: MADE BY AI.
    def test_self_higher_degree( self ):
        ''' Self has higher degree: self is truncated to other's degree. '''
        selfHarms = make_test_harmonics( degree= 4, cosStart= 10.0, sinStart= 20.0 )
        otherHarms = make_test_harmonics( degree= 2, cosStart= 1.0, sinStart= 5.0 )

        result = selfHarms.from_difference( otherHarms )

        expectedCos = np.array( [ 10.0, 11.0, 12.0 ] ) - np.array( [ 1.0, 2.0, 3.0 ] )
        expectedSin = np.array( [ 20.0, 21.0 ] ) - np.array( [ 5.0, 6.0 ] )

        np.testing.assert_allclose( result.cosCoeffs, expectedCos )
        np.testing.assert_allclose( result.sinCoeffs, expectedSin )
        self.assertEqual( result.harmonicsDegree, 2 )

    # NOTE: MADE BY AI.
    def test_difference_with_itself_is_zero( self ):
        ''' Subtracting a model from itself gives all zeros. '''
        selfHarms = make_test_harmonics( degree= 5, cosStart= 3.0, sinStart= 7.0 )

        result = selfHarms.from_difference( selfHarms )

        cosNum, sinNum = get_coefficient_index( 5 )
        np.testing.assert_allclose( result.cosCoeffs, np.zeros( cosNum ) )
        np.testing.assert_allclose( result.sinCoeffs, np.zeros( sinNum ) )

    # NOTE: MADE BY AI.
    def test_keeps_self_constants( self ):
        ''' Result uses self's gravity parameter and reference radius. '''
        selfHarms = make_test_harmonics(
            degree= 3, cosStart= 10.0, sinStart= 20.0,
            gravityParameter= 1.0, referenceRadius= 2.0 )
        otherHarms = make_test_harmonics(
            degree= 3, cosStart= 1.0, sinStart= 5.0,
            gravityParameter= 3.0, referenceRadius= 4.0 )

        result = selfHarms.from_difference( otherHarms )

        self.assertEqual( result.gravityParameter, 1.0 )
        self.assertEqual( result.referenceRadius, 2.0 )

    # NOTE: MADE BY AI.
    def test_inputs_not_modified( self ):
        ''' The input models are left unchanged. '''
        selfHarms = make_test_harmonics( degree= 3, cosStart= 10.0, sinStart= 20.0 )
        otherHarms = make_test_harmonics( degree= 3, cosStart= 1.0, sinStart= 5.0 )
        selfCosBefore = selfHarms.cosCoeffs.copy()
        otherCosBefore = otherHarms.cosCoeffs.copy()

        selfHarms.from_difference( otherHarms )

        np.testing.assert_array_equal( selfHarms.cosCoeffs, selfCosBefore )
        np.testing.assert_array_equal( otherHarms.cosCoeffs, otherCosBefore )


if __name__ == '__main__':
    unittest.main()
