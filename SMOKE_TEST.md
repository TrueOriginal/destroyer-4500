# Basic smoke test
Blender 5.2.2 LTS, Windows, background factory startup, one CPU thread.
- Register add-on: pass.
- A simple closed 2-unit cube, Stone preset, 3 requested pieces, Low detail, Keep Original enabled: FINISHED, 3 generated pieces, original still present; 1,088 triangles reported.
- Unregister: pass.
This is a minimal local smoke test, not a speed benchmark or compatibility certification. No artist assets were used.

## English localization (3.7.3)
Re-ran clean-background registration, English RNA labels/tooltips, Stone cube fracture (3 pieces, source retained), and unregister on Blender 5.2.2. Passed.

## Installation (3.7.3)
Installed the exact public ZIP via Blender Preferences add-on installation in a separate factory-startup profile. Enable/disable passed. No changes were made to the regular user profile.

## Documentation examples
Actual Workbench frames rendered from the public 3.7.3 ZIP: Stone (8 pieces), Wood (7 pieces). Piece offsets for visual inspection only. No physics simulation is claimed.

## Installation (3.7.4)
Exact new preview ZIP installed, enabled and disabled in an isolated Blender 5.2.2 user scripts profile. Passed. See [QA matrix](QA_MATRIX.md) for additional scenario checks.
