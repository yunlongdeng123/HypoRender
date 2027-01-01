"""Shared protocol for cold-start shape fitting and the opt-in training adapter."""
# Conservative lower endpoints in optical-axis metres. One raster channel per endpoint.
BINS=(.8,1.,1.25,1.6,2.,2.5,3.2,4.,5.,6.3,8.,10.,12.5,16.,20.,25.,32.,40.,50.,63.,80.)
BETA=.12
FLOOR=128
EPS=.001
ARMS=('control','direct','depth','unified')
# Fit schedule is separate from the full model's existing identity ramp.
RAMP=48
def bucket(np,z):
    return np.searchsorted(np.asarray(BINS,'f'),z-(.25+.015*z),side='right')-1
