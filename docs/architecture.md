# Architecture (diagrams)

Visual overview of **CalibCore**: build layout, runtime flow, configuration, and how the main executable relates to the reusable library.

> **Rendering:** Mermaid diagrams render on GitHub, many IDEs, and documentation sites. If your viewer does not support Mermaid, use the [Mermaid Live Editor](https://mermaid.live).

---

## 1. System context

What touches the outside world: user, files, OpenCV, Ceres, optional Python bridge.

```mermaid
flowchart TB
    subgraph User["Operator / automation"]
        U[Scripts / CI / notebooks]
    end

    subgraph App["Application"]
        MAIN["CalibCore"]
        RENDER["calib_render.so\n(Python ctypes)"]
    end

    subgraph Lib["C++ libraries"]
        direction TB
        L["calib-core, calib-targets,\ncalib-models, calib-solvers,\ncalib-eeprom"]
    end

    subgraph FS["Filesystem"]
        IMG[("Image folders")]
        CFG[("YAML/JSON run config")]
        OUT[("JSON, EEPROM, viz/")]
    end

    subgraph Ext["Third-party"]
        CV["OpenCV\n(detection, images)"]
        CERES["Ceres Solver\n(nonlinear least squares)"]
    end

    U --> MAIN
    U --> RENDER
    MAIN --> L
    RENDER --> L
    MAIN --> IMG & CFG & OUT
    IMG --> MAIN
    CFG --> MAIN
    L --> CV & CERES
```

---

## 2. CMake targets and link dependencies

How static libraries compose; `CalibCore` and `calib_render` sit on top.

```mermaid
flowchart BT
    MAIN["CalibCore\n(executable)"]
    RENDER["calib_render\n(shared)"]

    SOL["calib-solvers"]
    TGT["calib-targets"]
    MOD["calib-models"]
    EEP["calib-eeprom"]
    CORE["calib-core"]

    MAIN --> SOL & TGT & MOD & EEP
    RENDER --> SOL & TGT & MOD & EEP & CORE

    SOL --> MOD & CORE
    TGT --> CORE
    MOD --> CORE
    EEP --> CORE
```

- **calib-core:** types, interfaces, `ModuleFactory`, `CalibrationOrchestrator`, `CalibrationRunConfig`, `DetectionPipeline`, `FrameQualityFilter`, logging.
- **calib-targets / calib-models / calib-solvers / calib-eeprom:** concrete implementations selected by string id at runtime.

---

## 3. Core abstractions vs implementations

Runtime polymorphism: the factory builds **one** detector, **one** camera model, **one** solver, **one** EEPROM layout per run.

```mermaid
flowchart LR
    subgraph IF["Interfaces calib/core/interfaces"]
        ITD["ITargetDetector"]
        ICM["ICameraModel"]
        ISB["ISolverBackend"]
        IEE["IEepromLayout"]
    end

    subgraph Impl["Implementations src/"]
        T["targets/*\nCheckerboard, Charuco,\nAprilTag, Circular, DoE"]
        M["models/*\nPinhole, Brown–Conrady,\nOmni, Fisheye, …"]
        S["solvers/\nCeresSolver"]
        E["eeprom/\nBasicEepromLayout"]
    end

    IF --> Impl
```

---

## 4. End-to-end data flow (logical pipeline)

From pixels to parameters and exported artifacts.

```mermaid
flowchart LR
    subgraph In["Inputs"]
        F[("Frames\n+ paths")]
        Y[("CalibrationRunConfig\n+ optional target_config")]
    end

    subgraph Core["Processing"]
        D["Target detection\n(+ optional resize,\nframe quality, timeout)"]
        Q["Detection quality\ngate"]
        P["CalibrationProblem\n+ ProjectionModelAdapter"]
        S["Nonlinear solve\n(Ceres)"]
    end

    subgraph Out["Outputs"]
        J[("calibration_result.json")]
        B[("calibration_eeprom.bin")]
        V[("viz/, summaries\n(debug mode)")]
    end

    F --> D
    Y --> D
    D --> Q
    Q --> P
    P --> S
    S --> J & B
    S -.-> V
```

---

## 5. Configuration merge and validation

Defaults and `--config` merge with argv overrides into **`CalibrationRunConfig`**. After validation, **`target_config`** (if any) is merged into **`TargetFactoryOptions`**; **`ModuleFactory`** takes both the **validated run config** (for pipeline policy on detectors) and **options** (geometry).

```mermaid
flowchart TD
    DEF["Defaults"] --> R["CalibrationRunConfig"]
    CFG["--config file"] --> R
    ARGV["argv overrides"] --> R
    R --> V["validateCalibrationRunConfig"]
    V -->|invalid| X["Exit"]
    V -->|valid| OPT["TargetFactoryOptions\n+ target_config merge"]
    TC["Optional target_config"] --> OPT
    R --> OPT
    V -->|valid| F["ModuleFactory\ncreateTargetDetector(id, opt, runConfig)\netc."]
    OPT --> F
```

The factory’s **`runConfig`** argument is the validated merged **`CalibrationRunConfig`** (same as **`R`** after **`V`** succeeds).

---

## 6. `CalibCore` runtime (single mode, simplified)

High-level sequence after frames are loaded. Compare-all and AprilTag column search add loops not shown here.

```mermaid
sequenceDiagram
    participant Main as CalibCore main
    participant DP as runParallelTargetDetection
    participant Det as ITargetDetector
    participant Sol as ISolverBackend
    participant Model as ICameraModel

    Main->>Main: validateCalibrationRunConfig
    Main->>Det: createTargetDetector id, options, runConfig
    Main->>Model: createCameraModel
    Main->>Sol: createSolverBackend
    Main->>DP: detector, frames, PipelineSettings
    loop Per frame workers
        DP->>Det: detect (after resize / FQ / CLAHE)
    end
    DP-->>Main: ObservationSet or timeout error
    Main->>Det: evaluate ObservationSet
    Det-->>Main: DetectionQuality
    Main->>Sol: solve CalibrationProblem, ProjectionModelAdapter
    Sol-->>Main: CalibrationResult
    Main->>Main: JSON, EEPROM, optional viz
```

---

## 7. Library entrypoints: two detection styles

Embeddable library vs application-matching behavior.

```mermaid
flowchart TB
    subgraph Orch["CalibrationOrchestrator"]
        R1["run()\n(sync detect per frame)"]
        R2["runWithPipelineSettings()\n(shared DetectionPipeline)"]
    end

    subgraph Shared["Shared with CalibCore"]
        DP["runParallelTargetDetection\nframe_quality,\nCLAHE, timeout, pool"]
    end

    R1 --> Det1["detector->detect"]
    R2 --> DP
    DP --> Det2["detector->detect"]
```

Use **`run()`** for minimal tests; use **`runWithPipelineSettings()`** to match **`CalibCore`** detection behavior.

---

## 8. Detection pipeline internals (one frame)

What happens inside `runParallelTargetDetection` before `ITargetDetector::detect`.

```mermaid
flowchart TD
    A["Full-resolution frame"] --> E{"Frame quality\npipeline active?"}
    E -->|yes| F{"Passes blur/luma\ngates?"}
    F -->|no| G["Empty / rejected\nFrameObservations"]
    F -->|yes| H{"CLAHE enabled?"}
    E -->|no| I["Feed full-resolution\nimage to detector"]
    H -->|yes| J["CLAHE grayscale"]
    H -->|no| I
    J --> K["detectWithTimeout"]
    I --> K
    K --> L{"Timed out?"}
    L -->|yes| M["nullopt error path"]
    L -->|no| O["FrameObservations\n(full-res pixels)"]
```

---

## See also

- **[`configuration_layers.md`](configuration_layers.md)** — YAML layout, `target_config`, and API layers.
- **Root [`README.md`](../README.md)** — build, command-line flags, and feature list.
