<p align="center">
  <img src="docs/hero.png" alt="Stone and wood meshes fractured in Blender" width="100%">
</p>

<h1 align="center">DESTROYER 4500</h1>
<p align="center"><b>The object was fine a minute ago.</b><br>A free Blender add-on for making broken things.</p>
<p align="center">
  <a href="https://github.com/TrueOriginal/destroyer-4500/raw/refs/heads/main/release/destroyer-4500-3.7.4-preview.zip"><b>Download 3.7.4</b></a> |
  <a href="CHANGELOG.md">What's new</a> |
  <a href="QA_MATRIX.md">How it was tested</a> |
  <a href="https://github.com/TrueOriginal/destroyer-4500/issues">Something broke</a>
</p>

Blender 5.2 · English UI · GPL-3.0-or-later

## What does it do?

If you've ever had to model a pile of broken concrete by hand, you know the drill. Select the mesh, choose what it's made of, say how many pieces you want and press a button.

There are six presets: snow, stone, glass, metal, wood and ceramic. You can adjust the shape of the pieces, roughness of the cuts and the mesh detail. Cut again if you don't like the pieces. Use your own cutter mesh if you don't like the cut. The outside UVs are kept, the new surfaces get their own UVs.

## Go on, break something

Download the ZIP without unpacking it. In Blender, use **Edit > Preferences > Add-ons > Install from Disk**, choose the ZIP and enable DESTROYER 4500. Open the **N** sidebar.

### A block of concrete

1. Select a closed mesh in Object Mode (a beveled cube will do).
2. Pick **Stone / Concrete**, set **Pieces** to 8, turn on **Keep original** and choose Medium in **Mesh Detail & Budget**.
3. Press **Fracture Mesh**. Move a few pieces apart so you can see what's inside.

![Real 3.7.4 interface and eight fractured pieces](docs/ui-fracture.png)

![Stone result, actual Blender geometry](docs/stone.gif)

### A bit of wood

Choose **Wood** on another closed mesh and set a small piece count. Adjust **Piece Shape & Edges** if you want to experiment. Press **Fracture Mesh**.

![Wood result, actual Blender geometry](docs/wood.gif)

Both GIFs are real meshes from 3.7.3, rendered in Blender 5.2.2. The pieces were moved apart for the camera. Nothing was simulated. The screenshot above uses 3.7.4.

## Questions

**It broke the wrong object!**

When several objects are selected, the active mesh gets fractured. Select and process them one at a time. Two disconnected, closed solids joined into one mesh worked in the test too. Joining does not perform a Boolean union.

**My imported mesh looks closed, but it doesn't work.**

Some GLB files have seam-split vertices. Blender sees open edges even though you can't. Try **Merge by Distance** on a duplicate in Edit Mode, with a suitable tolerance. Check your UVs and normals afterwards. The test cube went from 24 vertices to 8 and fractured. We leave your original alone.

**Is it a destruction simulator?**

No. It makes editable mesh pieces. What happens to them afterwards is up to you.

**Does it work on everything?**

That would be nice. Start with a low piece count on a copy. Topology and scale matter.

## What has actually been checked?

Blender 5.2.2 LTS on Windows. The current ZIP installs, enables and disables. The tests cover the presets, quality settings, joined meshes, separate objects, OBJ round trips and the GLB caveat above. All 19 primary scenarios met their expected checks, including invalid input rejection. The [QA matrix](QA_MATRIX.md) and [smoke tests](SMOKE_TEST.md) have the details. Other versions, platforms and arbitrary production meshes are not verified yet.

No account, paid dependency or online service required. The old local updater isn't in this release.

## About

I made DESTROYER for my own work as a 3D artist, with AI-assisted coding. Now it's yours to play with too. If you find a bug, [tell me where it hurts](https://github.com/TrueOriginal/destroyer-4500/issues). Blender version, OS, steps and a small non-confidential example help a lot.

Free and open source under [GPL-3.0-or-later](LICENSE).
