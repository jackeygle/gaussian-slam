"""The heavy parts of loop closure in their own process, so that they cannot hold up the tracker. Reads and writes pickles."""
import pickle
import sys

import cv2

from gslam.posegraph import between, between_far, optimise

if __name__ == "__main__":
    out = sys.stdout.buffer; sys.stdout = sys.stderr; cv2.setNumThreads(1)
    while True:
        try: name, *x = pickle.load(sys.stdin.buffer)
        except EOFError: break
        pickle.dump(dict(optimise=optimise, between=between, between_far=between_far)[name](*x), out); out.flush()
