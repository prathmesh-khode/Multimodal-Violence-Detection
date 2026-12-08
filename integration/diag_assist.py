import numpy as np, config
from wrappers.ast_wrapper import ASTWrapper
m = ASTWrapper()
for name, wav in [("silence", np.zeros(160000, np.float32)),
                  ("noise",   (np.random.randn(160000) * 0.05).astype(np.float32))]:
    print(name, m.predict(wav))
import pickle
with open(config.CALIBRATOR_PATHS["ast"], "rb") as f:
    print("AST calibrator:", type(pickle.load(f)))