# QA matrix — 3.7.4

Local checks in Blender 5.2.2 LTS on Windows using synthetic geometry. These are not a certification of all production topology or a performance benchmark.

| Scenario | Outcome |
| --- | --- |
| Six material presets × Low and Medium | 12 scenarios passed |
| Stone, High | Passed |
| Multiple selected separate meshes, fractured sequentially | Active mesh processed; other selected source untouched; second cut left first family intact |
| Joined disconnected closed solids | 8 pieces; both islands represented |
| Rotation and nonuniform scale | Passed |
| Recut an active fracture piece | Passed |
| No selected mesh; open plane | Rejected as expected |
| Touching and overlapping joined closed shells; negative nonuniform scale | Passed for tested fixtures; not a Boolean-union guarantee |
| OBJ round trip | Passed |
| GLB round trip, seam-split cube | Rejected safely, original retained; both import merge settings left split edges |
| GLB copy with Merge by Distance | 24 to 8 source vertices, zero nonmanifold edges in copy, 4 pieces, original unchanged |

The 19 primary scenarios passed their expected checks. Four additional valid geometric fixtures passed; the GLB rejection and copy-weld workaround were checked separately. For valid fragments we checked nonempty and finite vertices, mesh.validate() not needing repairs, and sampled manifold edges. Use a copy and inspect the output before committing production edits.

The new UI was exercised in Blender's actual 3D viewport with a beveled demo block: 8 pieces generated, source retained. The exploded view is arranged for inspection, not a physical simulation.
