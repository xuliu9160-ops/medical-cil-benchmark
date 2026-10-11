import argparse
from common import W
from analysis import rebuild
if __name__ == '__main__':
 p=argparse.ArgumentParser(description='Reaggregate existing per-class metrics; no inference')
 p.add_argument('--seeds',nargs='+',type=int,default=[2027,2028,2029]);p.add_argument('--output')
 a=p.parse_args();rebuild(a.seeds,a.output or str(W/'outputs/summary'))
