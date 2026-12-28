"""Run the released scorer's dice_coefficient_numpy on edge cases. The function is extracted from the file given
as argv[1] with ast and executed alone (numpy only); nothing else in the file is run."""
import ast, sys
import numpy as np
src = open(sys.argv[1], encoding='utf-8').read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'dice_coefficient_numpy')
ns = {'np': np}
exec(compile(ast.Module(body=[fn], type_ignores=[]), 'dice', 'exec'), ns)
d = ns['dice_coefficient_numpy']
z = np.zeros((4, 4), bool)
one = z.copy(); one[0, 0] = True
other = z.copy(); other[3, 3] = True
half = z.copy(); half[0, :2] = True
cases = {'both empty': (z, z), 'prediction empty, reference 1 px': (z, one),
         'prediction 1 px, reference empty': (one, z), 'identical single pixel': (one, one),
         'disjoint single pixels': (one, other), 'partial overlap (1 of 2 px)': (one, half)}
for k, (p, g) in cases.items():
    print(f'{k:36s} {d(p, g):.6f}')
