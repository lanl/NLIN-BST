# 5D Black String Initial Data Solver

## How to build

It requires to have `cmake>=3.16` and `c++-17` compatible complier. 

To build, follow below in the current `initial_data` directory
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bs_id --help
```

## Solver types

This ID solver contains different options. 
| id_type | Default mesh | Perturbation | Meaning of tol |
|---|---|---|---|
| nonrotating_simple | 161 x 64 | A=0.1 in angular metric | fixed-point residual, 1e-5 |
| nonrotating_conformal | 161 x 64 | epsilon=0.02 in tracefree curvature | Newton residual, 1e-11 |
| rotating_exact | 17 x 12 x 16 | spin=0.5, uniform Kerr times circle | no solve |
| rotating_constraint | 17 x 12 x 16 | spin=0.5 and epsilon=0.001 | Newton residual, 1e-10 |

## Parameter files

`config` directory contains four examples.

## Format

We also support optional `clang-format`. From the root:
```sh
cmake -S . -B build -DBSID_ENABLE_CLANG_FORMAT=ON
cmake --build build --target format
cmake --build build --target check-format
```
The format target edits the C++ driver and headers in place. The check-format
target uses --dry-run --Werror and exits nonzero for formatting differences.

We recommend formatting before commit your update
