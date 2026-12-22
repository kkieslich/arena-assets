# arena-assets

Build, query, and manage 3D model databases for [Arena](https://github.com/Arena-Rosnav).

`arena-assets` converts datasets of assets (objects, materials, humans, and sounds) into a searchable database: models are converted with Blender, optionally baked with Isaac Sim, and indexed in [ChromaDB](https://www.trychroma.com/) so they can be queried by natural-language description.

## Installation

```sh
pip install "./src[db]"
```

Python 3.12. The `db` extra (ChromaDB) is needed for `db build`, `db query` and `db list`, everything else runs without it.

Model conversion (building objects, human previews, importing object datasets) runs in Blender, which only ships for Python 3.11. It lives in its own package, [`blender/`](blender), and runs as a worker process:

```sh
uv tool install --python 3.11 ./blender
```

That puts `arena-assets-blender` on PATH. To use an existing environment instead, set `ARENA_ASSETS_BLENDER` to the worker command, for example `ARENA_ASSETS_BLENDER="/path/to/venv/bin/python -m arena_assets_blender"`.

The repository is also an `ament_python` ROS package: in the Arena workspace it is a member of the shared uv workspace and `colcon build` installs the `arena_assets` console script for `ros2 run arena_assets arena_assets`. The Blender worker is not part of that build.

## Usage

### Fetch prebuilt assets

```sh
# list available assets
arena-assets net default list

# walk a source by folders: object count and size below each folder, then the files
arena-assets net arena-public browse Common/Object

# download assets into a local directory
arena-assets net default fetch -o ./models Common/Material/ABS_Hard_Leather

# only download specific model formats, skip annotations
arena-assets net default fetch -o ./models --format usdz --no-annotation
```

Every source lives on the asset store at `ARENA_ASSETS_URL` (default `https://storage.arena-rosnav.org`) and is a bucket name: `arena-public` is the anonymous bucket with a flat layout (models at `<domain>/<Type>/<name>`, worlds at `<name>`, benchmark configs at `suites|contests|manifests/<name>`), `arena-internal` needs a token, and `default` stands for `arena-public`. The `public` bucket (folders `public/models`, `public/worlds`, `public/benchmarks`) is deprecated: it is still read with a one-time warning per source and every write to it is refused. Every kind takes its sources from `ARENA_BUCKETS` (comma list, default `arena-public`), preceded by the per-family entries `ASSET_BUCKETS`, `WORLD_BUCKETS` and `BENCHMARK_BUCKETS` with duplicates dropped, and `ARENA_BUCKETS=,` without family entries turns network sources off. A source downloads into `$ARENA_ASSETS_DIR/<source>/`, and a push goes to a kind's first source unless `--bucket` names another. A world cannot share a name with a model domain folder (Casper, Common, Hospital, Office, Residential, Warehouse) or a benchmark folder (suites, contests, manifests). Every store request, the gcloud token refresh and every upstream request of an importer send the User-Agent `arena_assets/<version>+g<commit>[.dirty] Python-urllib/<python>`, the commit read from the checkout's git or, in a fork without one, from the fork's `release.json`, and the version alone with neither. Listing and existence checks read the bucket's `index.json` (object names, sizes, sha256) once per `ARENA_ASSETS_TTL` seconds (default 86400) into `$ARENA_ASSETS_DIR/.index/` (`$ARENA_DATA_DIR/assets` when unset, an error with neither set), revalidate it by ETag after that, and once more when a name is missing. An index whose `format` is newer than the client's (1, the default when it has none) fails with a request to update arena_assets. Downloads resume a partial `<file>.part` with a range request, are checked against the index sha256, and skip local files whose size and sha256 already match. A listed object the store answers with 404 is skipped with a warning, since the index can briefly list objects already gone. Every `net` verb reports a failure as one `error:` line on stderr and exits 1: no token (with how to get one), a refused token, a 403 naming the owner, a refused overwrite, an unreachable store. `arena test` and CI point `ARENA_ASSETS_URL` at a dead loopback port, so test suites never reach the store.

### Build a database

```sh
arena-assets db ./models build -i ./dataset
```

Build options are passed with `-o key=value`:

| option | asset types | effect |
| --- | --- | --- |
| `formats` | object | comma-separated model formats to export (`*` for all) |
| `previews` | object | render preview images |
| `max-texture` | object, material | fit every texture into this many pixels on its longer side and store 16-bit maps with 8 bits per channel (default `2048`, `0` keeps them as they are) |
| `procthor` | object, material | export a ProcTHOR-compatible `asset-database.json` |
| `bake-mdl` | object | bake embedded MDL materials with Isaac Sim |
| `recompute-affordances` | object | recompute the z range of every affordance slot, hand-set ones included |

Each type is discovered under its own directory of the dataset (`Object`, `Material`, `Human`, `Sound`).

`--overwrite` controls re-building: `skip` (default) keeps existing entries, `overwrite` rebuilds them, `annotations` only refreshes annotations.

### Object lights

An object's `annotation.yaml` may carry `lights:`, one entry per light it emits: `name` (default `light`), `fixture` (`bulb`, `spot`, `downlight`, `panel` or `tube`), `pose` in the frame of the built model as `[[x, y, z], [w, x, y, z]]` or `[[x, y, z], [roll, pitch, yaw]]` (the light emits along the local -z axis of that pose, so `[1, 0, 0, 0]` shines straight down), `lumens`, `cct_K` (default 6500), for a spot `cone_deg`, and on an articulated object `link`. The build fills it from the lights of the source model (point lights become bulbs, spots keep their cone, area lights become panels or downlights, suns are skipped) unless the source annotation already lists lights, and strips the lights from every exported model, so the annotation is the only place an object's light lives. glTF sources carry point and spot lights, USD sources also carry area lights.

The stored lumens are what the runtime renders. A light from a non-USD source takes 683 lm per Blender watt and its color temperature from the light color. A Blender spot's power is that of a point light of the same on-axis intensity, so a spot keeps `683 * W * sin^2(cone/2) / 4`, the flux the runtime puts into its cone. A USD source's lights take their photometry from UsdLux, not from Blender's watts: `intensity * 2^exposure` (divided by the world-space surface area when `normalize` is set) over the world-space emitting area, sized by the prim's world scale, with `colorTemperature` when `enableColorTemperature` is set and a shaping cone below 90 degrees making a spot. The lumens invert the runtime's Isaac mapping (`intensity = 5 * lumens / (pi * fixture area)`, divided by `sin^2(cone/2)` for a spot): `pi * radiance * area / 5`, the area a spot's face area times `sin^2(cone/2)`, a sphere's area `4 * pi * r^2`. The runtime fixture then emits in Isaac the flux the source emits, so an asset authored for Isaac renders there as authored. The build matches each Blender light to its prim by name and ancestors, a light it cannot match keeps the Blender rule.

On an articulated object every extracted light gets `link`, the link of the articulation node it sits under by the rule that assigns meshes to links (the light's name or its nearest listed ancestor), the root link for the rest. The runtime moves a light with its link as the joints move.

A light may also carry `glow`, the name of the Blender material whose surfaces glow while the light is on. The build gives each extracted light the nearest emissive material: one whose Principled BSDF has a constant, non-black `Emission Color` and an `Emission Strength` above 0 (a textured emission never counts), measured from the light to the center of the bounding box of the faces using the material. Several lights may share one material, and an emissive material nearest to no light is left as it is. A hand-annotated `glow` must name a material used by the model, otherwise the build of that object fails with the list of its materials. Glow materials ship dark: their emission is cleared in every exported format, and the simulator lights them with the lamp. In the SDF export each glow material is a visual of its own, `glow_<material>` with the mesh `<name>.glow_<i>.dae` (`i` counts the glow materials in sorted name order), next to `visual` with the remaining faces in `<name>.dae`. A glow visual carries a `<material>` with the base color as `ambient` and `diffuse` and a black `specular` and `emissive`, unless the base color is textured.

### Object affordances

An object's `annotation.yaml` may carry `affordances:`, a map from an affordance kind to its slots. The only kind is `sit`, and an unknown kind fails the build of that object. A slot is a `bbox` over the seat surface in the frame of the built model, `[[x_min, x_max], [y_min, y_max]]`, and a `yaw`: the directions a person sitting there may face, an angle in radians, an axis (`+x`, `+y`, `-x`, `-y` or `xy`, as for `face`) or a list of them. A body rests anywhere inside the bbox and the legs hang over its edge, so each yaw points at an open edge of the seat. Slots of one object may overlap. Slots parse with `arena_simulation_setup.utils.affordance`, which the Arena workspace provides, so a standalone install reads and builds objects with affordances only next to it and lists such objects without their affordances.

```yaml
affordances:
  sit:
    - {bbox: [[-0.46, 0.48], [0.03, 0.72]], yaw: -y}
    - {bbox: [[-1.30, -0.56], [-1.13, -0.26]], yaw: [+x, -y]}
    - {}
```

The build adds a z range to each slot, from the floor of the object's bounding box up to the height of the seat surface seen from above inside the bbox: on a 2 cm grid of the model's top view, the 2 cm height bin between 0.2 and 0.9 m that covers the most cells, as the median of the cells within 5 cm of it. Without such a surface it takes `min(0.45, object height)` and warns. A slot whose source bbox already has a z range keeps it unless the build runs with `-o recompute-affordances`. A slot without a bbox, `{}` or `{yaw: ...}`, gets a square of up to 0.45 m clipped to the object, centered on the seat surface covering the most of the top view (the bbox center when there is none), facing its `yaw` or else `face`. At most one slot per kind may leave its bbox to the build. `--overwrite annotations` copies the z ranges of the last build, matching slots by their x and y ranges and the slot without a bbox to the one built slot no source bbox matches, when it faces the same way, and places the remaining slots (all of them with `-o recompute-affordances`) on the model the last build left in the database, so no model is exported again. Without that model, or when placing fails, the slots stay unplaced and the build warns.

`ObjectAnnotation.query_affordance(kind, slot)` returns a placed slot, one with a bbox and a yaw, as an `AffordanceSlot` and `affordance_slots()` returns every placed one. The slot schema (`Slot`, `structure_affordances`), the placed `AffordanceSlot` and the claims on them all live in `arena_simulation_setup.utils.affordance`, so the build and the runtime read slots the same way: an `AffordanceClaims`, one per placed object, keeps no two overlapping affordance boxes occupied at the same time, across all kinds. `available(kind)` lists the slots that overlap no occupied one, `closest(xy, kind)` returns the available slot nearest to an object-frame point (by distance to its box, 0 inside), and `claim` refuses a slot whose box overlaps an occupied one. Build it as `AffordanceClaims(annotation.affordance_slots())`, or as `AffordanceClaims.parse(affordances)` from the `affordances` block of a built `annotation.yaml`. A slot without a z range overlaps through all heights.

`arena-assets semantic seats` proposes sit slots with Gemini (install `arena_assets[vlm]` and set `GEMINI_API_KEY`):

```sh
arena-assets semantic seats propose ./dataset --renders ./models --out seats.yaml [--only Residential/Object/Sofa_B]...
arena-assets semantic seats apply seats.yaml ./dataset [--overwrite]
```

`propose` first asks which objects are for sitting, by asset path and description in batches of 50, unless `--only` names the assets. For each of them it sends the top-down and perspective previews of a build with `-o previews` and the worked example [seats_example.yaml](src/arena_assets/semantic/seats_example.yaml), asks `--samples` times (default 3) and keeps the slot count most answers agree on, the median box of matched slots and the facings most answers name. The example object is asked without its own example. It prints the tokens used and merges each object's proposal into `--out` as soon as it has it, keeping the objects already there. It stops at the first object whose samples all fail, the proposals so far kept. `apply` writes reviewed proposals into the source annotations, skipping objects that already have `sit` slots unless `--overwrite`, with which an empty list removes them. It checks every proposal before writing any file.

### Object articulation

An object's `annotation.yaml` may carry `articulation:`, the links of its meshes, the joints between them and named joint states. `links` maps each link name to the source nodes whose meshes it takes, and a link may list no node (the intermediate link of a joint with two degrees of freedom). A joint has a `name`, a `type` (`revolute`, `prismatic`, `continuous` or `fixed`), a `parent` and a `child` link, an `origin` point and a unit `axis`, a `limit` `[lower, upper]` for revolute (radians) and prismatic (meters) joints, an optional `velocity` (rad/s or m/s), an optional `role` (`door`, `drawer`, `lid`, `cover`, `hatch`, `flap`, `window`, `hinge`, `handle`, `knob`, `button`, `switch`, `latch` or `lock`) and optional `dynamics`, the passive physics the source authors, each part optional: `friction` in N or N m, or `friction_coefficient`, PhysX's unitless joint friction that scales with the joint's load, `damping` in N s/m or N m s/rad, `armature` in kg or kg m^2 and a `spring` `{stiffness, rest}` in N/m or N m/rad pulling the joint toward `rest`, and an optional `latch` `{by, release}` holding the joint at its closed value while the limited joint `by` sits short of `release` (default 0.5), a fraction of its range, as a door bolt holds until its handle is pressed. `materials` maps a link to the surface its colliders have, `static_friction` and `dynamic_friction` coefficients and a `restitution` in [0, 1]. `states` maps a state name to the values of some joints. The links form one tree under the root link, the one no joint has as its child. `detents` names positions of single joints, `<joint>: {<name>: <value>}` with each value inside the joint's limit, such as the clicks of a dial, read and written at runtime as the joint's `setting.` field, and the build scales prismatic ones with the model like the states. State, joint and detent names avoid the runtime's field names `state`, `target`, `moving`, `blocked`, `openness`, `pos`, `angle`, `setting` and `q`.

```yaml
articulation:
  links:
    cabinet: [body]
    door: [door]
    drawer: [drawer_front, drawer_box]
  joints:
    - {name: hinge, type: revolute, parent: cabinet, child: door, origin: [0.45, -0.3, 0.0], axis: [0, 0, 1], limit: [0.0, 1.6]}
    - {name: slide, type: prismatic, parent: cabinet, child: drawer, axis: [0, -1, 0], limit: [0.0, 0.35], velocity: 0.2, role: drawer, dynamics: {friction: 4.0, damping: 10.0}}
  materials:
    drawer: {static_friction: 0.5, dynamic_friction: 0.3}
  states:
    closed: {hinge: 0.0, slide: 0.0}
    open: {hinge: 1.6, slide: 0.35}
  detents:
    hinge: {ajar: 0.4}
```

The modeled mesh is the object at all joint values 0, where every link frame coincides with the model frame. In a build dataset, `origin` and `axis` are in the frame of the source model in meters, Z up, as for `collider:`, and the build moves them with the model when it stands the model upright on the floor, so the built annotation holds them in the frame of the built model. The articulation parses with `arena_simulation_setup.utils.articulation`, which the Arena workspace provides, and an articulation that does not parse keeps the object out of the build with the reason.

A mesh object of the model belongs to the link whose nodes name it or its nearest listed ancestor, both compared without Blender's duplicate suffix such as `.001`, and the root link takes every mesh no link claims. A USD source of an articulated object loads with every Xform kept as an object of its own, so an Xform holding a single mesh is a node under its own name. A listed node that matches no object fails the build of that object with the missing nodes and the objects the model has.

Next to the whole models at rest, which stay as without an articulation, the build writes:

- `links/<link>/` for every link with meshes: a static object bundle in the build's formats plus `obj` (`<link>.usdz`, `<link>.sdf/<link>.sdf`, `<link>.obj/<link>.obj`, ...), its geometry in the frame of the built model, and an `annotation.yaml` with the link's `name`, `path` and `bounding_box`. Its USD meshes get the static triangle-mesh collision the object's have, and an object `collider:` is not baked into links.
- `<name>.urdf`: one URDF link per articulation link, each link frame at its parent joint, visual and collision meshes `links/<link>/<link>.obj/<link>.obj` offset back into the model frame, a 1 kg inertia of the link's box, a `<limit>` with the joint's velocity on revolute and prismatic joints, and a `<dynamics>` with the authored `damping` and `friction`.
- `<name>.articulated.usda`: a Z-up meters stage whose default prim `/<name>` is the articulation root, one rigid body Xform of 1 kg per link referencing the link's USD model (links without meshes are empty Xforms), a fixed joint from the world to the root link, and per joint a `PhysicsRevoluteJoint` (also for continuous joints, without limits), `PhysicsPrismaticJoint` or `PhysicsFixedJoint` between the parent and child link with the joint axis as its X axis, limits in degrees or meters, the authored dynamics as `physxJoint:jointFriction` and `armature`, an axis friction effort and a force drive carrying the damping and the spring (gains and rest per degree on angular joints), and each link with a material bound to a `physics_material` of its own for physics. The build writes it when it exports a USD format.
- `swept` in the built `articulation:`, the box `[[x_min, x_max], [y_min, y_max], [z_min, z_max]]` the links cover over every reachable joint value. `bounding_box` stays the box at rest.

The database stores `articulated` for every object and the articulation as JSON for an articulated one. The runtime fills what a joint does not author from its role and kind, see the [sim README](../arena_runtime/arena_runtime/arena_runtime/sim/README.md). `--overwrite annotations` keeps the articulation of the last build, since a changed articulation changes the exported links, and warns that a source articulation the last build lacks needs a model build.

### Sound assets

A sound asset is a directory `Sound/<Name>/` holding its wav files and a `<Name>.yaml` manifest (version 2: `kind`, `level_db`, `loop`, `variants`, optional `desc` and `tags`). The manifest is the only annotation source: the build derives `annotation.yaml` from it (tags are the manifest tags, every variant's tags, and `kind::<kind>`, stamped with the ASA revision) and fails on a manifest with the wrong version or without `kind`, `level_db` or `variants`.

```sh
arena-assets db ./sounds build -t sound -i ./dataset
arena-assets db ./sounds query sound "robot motor hum" --filter "level_db>50"
arena-assets db ./sounds query sound "steps on wood" --filter "kind=footstep" -n 3
```

`kind`, `loop`, `level_db`, and the comma-joined variant ids are stored as metadata.

### Import upstream datasets

```sh
arena-assets import                         # registered sources by kind, with license verdict and host
arena-assets import object                  # sources of one kind
arena-assets import object gso              # item ids of one source
arena-assets import object gso Cole_Hardware_Hammer_Black -o ./gso
```

Each import converts items of an upstream dataset (objects, materials, worlds, scenarios, benchmark suites, sounds, recorded episodes) into local items under the imported root, marked with an `ATTRIBUTION.yaml`. [IMPORTING.md](IMPORTING.md) documents the pipeline and every source.

### Private buckets

Reads are anonymous until the store refuses them with a 401 or 403, then they retry with a bearer token from the `ARENA_ASSETS_TOKEN` environment variable, `gcloud auth print-access-token`, or, without a working gcloud CLI, a token refreshed from the active account's login in the gcloud config directory (`$CLOUDSDK_CONFIG`, default `~/.config/gcloud`), in that order. The store accepts tokens of the gcloud CLI client only. `GET <ARENA_ASSETS_URL>/_api/whoami` with the token shows what it may read and write. The `arena-public` bucket never needs a token, and private access is `ARENA_BUCKETS=arena-public,arena-internal` in `$ARENA_WS_DIR/.env`.

### Upload a built database

```sh
arena-assets net arena-public author ./models -d Common
```

Files whose sha256 the index already lists under the same name are skipped, everything else is sent with `PUT` and its `X-Content-SHA256`. The last stdout line is a JSON summary, `{"files", "sent", "skipped", "bytes"}`. Existing objects with other content are replaced, `--no-overwrite` makes the store refuse them instead. The store takes files up to 4 GiB and the upload checks every file before it sends the first. Uploading requires write access: a token is taken from `--token`, then as for reads. A refusal prints the store's reason, which names the object's owner.

### Delete objects

```sh
arena-assets net arena-internal delete recordings/take.mp4
arena-assets net arena-internal delete -r worlds_draft/office
```

`-r` deletes every object below each named folder, a whole source is never selected. Each deleted name is printed. Only the object's uploader or an admin may delete it, with the same token resolution as uploads.

### Query

```sh
# best match (prints the asset path)
arena-assets db ./models query material "light brown wood"

# top 5 matches with distance scores
arena-assets db ./models query object "office chair" -n 5 --scores

# constrain by size (width/depth/height/volume in meters, repeatable)
arena-assets db ./models query object "office chair" --filter "height<1.0" --filter "volume>0.05"

# list everything of a type
arena-assets db ./models list material
```

All logs and progress bars go to stderr; stdout only carries the results, so output can be piped.

### Splat walls and objects

`arena-assets splat` turns a trained 3D Gaussian splat of a real wall into an object bundle that a wall kind places with its `model:` directive. With `--object` it frames a free-standing object instead, see [Splat objects](#splat-objects). The recipe for a wall, from capture to a pushed bundle:

1. Capture a phone video or photos of the wall area and run COLMAP on them (3DGRUT reads COLMAP layouts).
2. Train with 3DGRUT and export OpenUSD:

   ```sh
   python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=<scene> out_dir=<out> experiment_name=<name> \
       dataset.downsample_factor=2 strategy.add.max_n_gaussians=4000000 \
       export_usd.enabled=true export_usd.export_cameras=false export_usd.export_background=false
   ```

   4M Gaussians at downsample factor 2 gave the best look, about 20 min on an RTX PRO 6000. Export without cameras and background, because Isaac's SpawnPrims turns the default light off for assets that carry lights.
3. Register and crop the export into a bundle directory that the object resolver finds, for example a world's `assets/Common/Object/<name>`:

   ```sh
   arena-assets splat <out>/<name>/<run>/export_last_lightfield.usdz ./assets/Common/Object/<name> --points <name>.txt --width 3.2 --height 2.5
   ```

   Registration, crop and `--drop` boxes are given in the wall frame: meters, origin at the base midpoint of the captured wall, X along the wall, Y facing into the room and Z up, with Y = 0 on the captured wall plane. `--points FILE` fits the registration (uniform scale, rotation, translation) from at least 3 non-collinear correspondences, one `sx sy sz tx ty tz` per line (a point in the source stage and the same point in the wall frame), and prints the fitted scale and the RMS residual in meters. `--matrix` takes a known transform instead: 16 numbers in one quoted argument, row-major, `p_target = M @ p_stage`.

   The crop keeps X within `--width`, Z from `--floor` (default 0.03) to `--height`, and Y from `-behind` (default 0) to `--depth` (default 0.05). Captured geometry is seen by Isaac lidar and depth cameras but has no collision, so the default keeps only 5 cm in front of the wall plane and deeper crops are opt-in. `--drop 'XMIN YMIN ZMIN XMAX YMAX ZMAX'` (repeatable) removes the Gaussians inside a wall-frame box. `--max-scale` (default 0.2 m) removes oversized Gaussians, which would blow up the extent.

   The bundle origin is the wall base midpoint at the back of the crop: the bundle is the wall frame shifted by `+behind` along Y, and the physical wall of the wall kind sits at its Y = 0, so the whole capture lies in front of that wall. With the default `--behind 0` nothing behind the captured wall plane is kept. With `--behind B` the captured wall surface stands B meters in front of the physical wall, seen by lidar and depth cameras but not solid.

   The bundle holds `<name>.gaussians.usdc` (the kept Gaussians), `<name>.usda` (a Z-up wrapper in meters that carries the registration), `annotation.yaml` and, with `--collider-mesh`, the collider (see [Splat colliders](#splat-colliders)).
4. The rule: anything standing out from the wall must be wholly inside or wholly outside the crop, otherwise its cut parts float. A floor plant whose leaves reached into the crop had to be taken out with `--drop`.
5. Publish with `arena asset push object <name>`.
6. Place it in a wall kind:

   ```yaml
   main:
     - material: Plaster_Wall      # the wall: collision, lidar, map, and the backdrop behind the capture
       height: 2.6
       shadows: false
     - model: <name>
       at: 50%
   ```

   - The segment is an ordinary drawn wall on the wall line.
   - It shows through holes in the capture.
   - `shadows: false` keeps simulator shadows off the capture, whose lighting is baked in.

   Isaac only: Gazebo and the other simulators skip the USD-only object and draw the wall.

#### Splat objects

`--object` frames a free-standing object, captured from all sides, as a bundle that worlds and scenarios place like any other static object. Capture and training follow steps 1 and 2 above, then:

```sh
arena-assets splat <export>.usdz ./assets/Common/Object/<name> --object --matrix '<16 numbers>' --width 1.2 --depth 1.2 --height 1.1
```

- Registration, crop and `--drop` boxes are given in the object frame: meters, origin on the floor under the object center, X and Y level with Y toward the object front, Z up. `--points` and `--matrix` work as for walls.
- The crop keeps X within `--width`, Y within `--depth` (required), both centered on the origin, and Z from `--floor` (default 0.03, which cuts the captured floor away) to `--height`. `--behind` applies to walls only.
- The bundle origin is the object frame origin, so a pose at floor height stands the object on the floor, and `annotation.yaml` records the crop as the bounding box.

Place it like any other object, in a world level's or a scenario's `objects:` list:

```yaml
objects:
  - {name: garden_table, model: <name>, pose: [5.0, 4.0, 0.0]}
```

Without a collider the object is visual only. Isaac cameras, lidar and depth cameras see it, physics does not: robots drive through it. The task generator keeps spawns and goals off its bounding box, and humansim receives the box as an obstacle. The capture's lighting is baked in. Isaac only: Gazebo and the other simulators skip it.

#### Splat colliders

`--collider-mesh FILE` gives a splat bundle a collider at build time. FILE is a triangle mesh of the same capture, `.obj` or `.ply`, in the source stage frame of the export, for example a surface reconstructed from the training views. Building that mesh is outside this tool. It is registered with the same `--matrix` or `--points` as the Gaussians and cropped by the same box: a triangle stays only with all its corners inside the crop and none inside a `--drop` box, and the verb prints how many it keeps. The kept triangles are baked into `<name>.usda` as described under [Colliders](#colliders). The bundle has no SDF of its own, so the verb also writes `<name>.sdf/<name>.sdf` holding only the collision: Gazebo then has the obstacle without the capture.

Without a mesh, `--generate-collider` builds the collider from the kept Gaussians instead. It needs `pip install './src[collider]'` (scikit-image, fast-simplification, scipy, torch) and runs on a CUDA GPU when torch sees one, otherwise on the CPU, which takes minutes.

```sh
arena-assets splat <export>.usdz ./assets/Common/Object/<name> --object --matrix '<16 numbers>' --width 1.2 --depth 1.2 --height 1.1 --generate-collider
```

Virtual cameras render depth images of the splat, in rings at robot sensor heights (0.3 and 1.0 m), on a dome above and, in a second pass, inside the free space found, for example under a table. A pixel sees the surface where the Gaussians along its ray have blocked half the light, which is where Isaac's lidar and depth cameras see it. The images are fused on a 1 cm voxel grid where the cameras vote, so thin, semi-transparent parts that only some rays see stay, and space no camera saw through stays solid. The collider stands 1 cm outside the surface, reaches down to the floor and is baked like an attached mesh; `annotation.yaml` records the settings under `collider_source:`. Running `splat` again builds it again, and `arena-assets collider <bundle> --remove` takes it out.

#### Scan to world

`arena-assets splat-segment SCAN --detect --out-world WORLD` turns a scan bundle into a world with its objects carved out and tagged, and its tactile guidance strips drawn. SCAN is a world directory as the scan pipeline writes it:

- `world.yaml` with the level's `zones`, `walls` and, where there are any, `stairs`, `escalators` and `ramps`;
- for every wall `kind` in it, `assets/Common/Wall/<kind>/<kind>.yaml` in the bundle, unless Arena's own assets have that kind. The run checks this the way Arena resolves walls, before it starts and again on the written world, and stops on a kind it cannot resolve;
- one object whose bundle under `assets/Common/Object/<model>/` holds the scan splat (`<model>.usda` over `<model>.gaussians.usdc`) and its collider mesh `<model>.collider.obj`. It is found by itself; `--scan-object NAME` names it when there are several.

SCAN is never written to. WORLD is a copy of it with:

- each object as its own bundle `assets/Common/Object/<label>_<nnn>/` (Gaussians, cropped collider, `annotation.yaml` with ASA tags), placed in `world.yaml` `objects:` facing open floor, and named in `kg.yaml` when there is one;
- the 0.30 m tactile strips as `tactile_paths:` of the level;
- the objects subtracted from the scan splat and its collider, and the walls flattened, as `splat-segment` does without `--detect`. Where a wall bent around an object, it now runs straight and the floor it freed joins the zone next to it. `map/<level>.png` is then rendered again from the zones and walls, the way Arena renders it, so the map always matches world.yaml.

`flowedit build WORLD` and `flowedit demand WORLD --propose` take it from there.

The stages, each kept in the work directory (`--work-dir`, default `WORLD.detect` beside WORLD):

1. Floor height under every point, from the collider mesh.
2. A top-down 2 cm orthomosaic of the floor, and the tactile strips on it: a bank of four-rib filters, checked with SigLIP. `--no-tactile` skips them.
3. Virtual cameras every 4.2 m (`--camera-spacing`) along the middle of the walkable floor, at eye height, looking four ways. In each view Grounding DINO finds facility furniture (`--classes`), SAM 2 cuts it out, and the cut-outs are lifted onto the Gaussians that show them. Cut-outs of the same thing from different views merge into one 3D candidate, kept when at least two views agree.
4. A local vision-language model looks at up to three views and a top-down patch of each candidate, with its size and SigLIP's guesses, and names it or rejects it as part of the building. Its replies are kept in `grounding.json`.
5. The accepted candidates are carved and placed, then the post-processing runs.

`--resume` reuses the stages already in the work directory, as long as the scan and the detection options are the same; a changed VLM model only redoes stage 4. `report.json` lists what was found and rejected, and the time and peak GPU memory of every stage.

It needs `pip install './src[detect]'` (torch, torchvision, transformers, scipy, scikit-image, OpenCV, Shapely) and `arena_simulation_setup` from the Arena workspace, whose `WorldView` gives the walls (with stair sides and zone outlines, cut at doors) and the flights the floor masks are cut from. The detection models download from Hugging Face on first use: `IDEA-Research/grounding-dino-base`, `facebook/sam2.1-hiera-large` and `google/siglip-base-patch16-384`, changed with `--detector-model`, `--segmenter-model` and `--embedder-model`. They run on the GPU when torch sees one (`--device`).

The VLM is any OpenAI-compatible server at `LLM_API_ENDPOINT`, the variable Arena's `vllm` feature sets. `--vlm-model` names the model it serves (default `Qwen/Qwen2.5-VL-7B-Instruct`; through Arena's proxy the served name, for example `qwen`). The scan stays on this machine: an endpoint that is not on this machine or the private network is refused unless `--allow-remote-vlm` is given, and nothing falls back to a hosted service. With Arena's `vllm` feature, set `model: Qwen/Qwen2.5-VL-7B-Instruct` and `reasoning_parser: none` in its `config.yaml` (Qwen2.5-VL does not think, and vLLM's `qwen3` parser would file its answers as reasoning; the run stops with an error then), and a `gpu_memory_utilization` that leaves room for the weights, about 17 GB.

On a GPU too small for the detection models and the VLM together, run in two steps: `--candidates-only` stops before the VLM, then start the VLM server and run again with `--resume`.

What it needs, measured on one NVIDIA H200 (other GPUs are slower; the memory is the same):

| Scan | Gaussians | Floor extent | Cameras | Run time | Peak GPU memory (detection) | Peak RAM |
|---|---|---|---|---|---|---|
| one floor of a small building | 2.0 M | 22 × 26 m | 44 | 1 min | 13.2 GB | 3.3 GB |
| one floor of a mid-size building | 5.7 M | 48 × 34 m | 92 | 2 min | 15.6 GB | 3.7 GB |
| a large concourse | 16.6 M | 170 × 315 m | 880 | 17 min | 13.9 GB | 8-11 GB |

- The detection models need about 14-16 GB whatever the scan size. The orthomosaic and tactile stages grow with the floor's extent: 11.4 GB for the large concourse (an 8600 × 15850 px orthomosaic), 3 GB for one floor.
- The run time grows with the number of cameras, about 0.7 s each (4 views), and about 2 s for each 3D candidate the VLM looks at.
- The VLM (Qwen2.5-VL-7B in bf16) needs its own 17 GB of weights plus a little cache, about 20 GB. A 24 GB GPU runs the two in turn with `--candidates-only` and `--resume`; a 40 GB or larger GPU runs both at once.

```sh
pip install './src[detect]'
LLM_API_ENDPOINT=http://localhost:4000 arena-assets splat-segment ./scans/hall --detect --out-world ./worlds/hall --vlm-model qwen
```

### Colliders

An object's `annotation.yaml` may name a collider mesh under `collider:`. It replaces the object's collision in every model the bundle holds, while cameras, lidar and depth cameras keep seeing the visual model:

- USD (`<name>.usdz`, `.usd`, `.usda` or `.usdc`): an invisible static triangle-mesh collider `collider/mesh` under the default prim, with the collision of the visual meshes switched off (`physics:collisionEnabled = false`). Without one, the build gives every visual mesh a static triangle-mesh collision, as the SDF has.
- SDF (`<name>.sdf/<name>.sdf`): the only `<collision>`, named `collider`, with the mesh `<name>.collider.obj` next to the SDF. An SDF without one collides with its visual meshes.
- The mesh itself stays in the bundle as `<name>.collider.obj`, which the built annotation names.

In a build dataset, `collider:` names an `.obj` or `.ply` triangle mesh in the object's source directory, in the frame of the source model in meters, Z up. The build moves the mesh with the model when it stands the model upright on the floor, then bakes it into every exported format.

`arena-assets collider BUNDLE MESH` does the same for a built bundle directory, for example a pulled object or a world-local copy:

```sh
arena-assets collider ./assets/Common/Object/<name> <hull>.obj
arena-assets collider ./assets/Common/Object/<name> --remove
```

- MESH is an `.obj` or `.ply` triangle mesh (ASCII or binary, polygons are split into triangles) in the bundle frame, the frame of the bundle's models in meters, Z up. `--matrix` maps a mesh from another frame into it.
- It bakes into the models present in the directory and prints them. A bundle pulled with only some formats gets the collider only in those.
- Running it again replaces the collider. `--remove` takes it out of the models, which then collide as they were built, and deletes `<name>.collider.obj` and the annotation entry.
- `arena asset push object <name>` publishes the changed models with the bundle.

## If your materials are missing in the output model

USD files can contain embedded MDL materials, which need to be baked before Blender can bake them correctly.
You can specify `-o bake-mdl=/path/to/isaacsim/python.sh` to enable automatic baking of MDL materials during database build.
Specifying `-o bake-mdl` without a path uses a docker image from the [Nvidia nvcr registry](https://nvcr.io/nvidia/isaac-sim). (May not work consistently.)

## Development

```sh
pip install "./src[db,test]"
pre-commit install

pytest tests/
ruff check . && ruff format src
```

`pytest tests/` leaves out the tests marked `network`, which reach the upstream hosts of the
importers. `pytest -m network tests/` runs them.
