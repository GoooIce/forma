# Forma 仓库下一阶段演进方向调研报告

> [!NOTE]
> **历史调研快照（2026-12-08）**：本报告基于 `HEAD = 488be46`（8 crate workspace，尚未引入 `forma-cae` / `forma-fea`）时的代码与外部调研形成，保留作为决策背景档案。此后演进状态如下：
> - **`#1 forma-fea`（含共享底座 `crates/forma-cae`）已在 PR #33 交付合入**，当前 `GoooIce/forma` 为 `v0.4.6` 10-crate workspace。
> - **最终 `Case Spec`、求解器与 opt-in MCP 契约（`fea_run`、`fea_inspect`、`fea_compare`、`fea_lint_inp`）以 [`ADR-0005`](../adr/0005-forma-fea-optional-addon-and-shared-cae-base.md) 为准**，已取代本报告第 4 节中的早期探索性 TOML 片段与 `fea_materials` 工具草案。
> - **核心 MCP `<= 1,000 o200k` 预算与 `Optional Addon` 治理以 [`ADR-0006`](../adr/0006-optional-addon-governance-and-scope-boundaries.md) 为准**；v1 之后的 `forma-print` → `forma-fea` 交接契约（`forma.print-handoff.v1`）与离线 Agent E2E 可观测性基准以 [`Spec #38`](https://github.com/GoooIce/forma/issues/38) 为准。

- **调研日期**：2026-12-08
- **代码基线**：`forma` `v0.4.6`（`HEAD = 488be46`，PR #24 `feat(cfd)` 已合入；`origin = GoooIce/forma`，较 `upstream = wrong-nebula/forma` 本地基线 `20fd619` 领先 57 个提交）
- **调研范围**：全仓 8 个 Rust workspace crate（实测 `77,142` 行核心/插件源码）、4 份 ADR、5 份 `contribute/` 蓝图、`research/` 离线知识库、GitHub Issues/PRs（`origin` 与 `upstream`），以及 FEA / 机器人仿真 / 3D 打印切片器 / UE5 / CNC CAM / KiCad 等外部一手规范与开源仓库。
- **保存路径说明**：本报告落盘于 `docs/research/next-direction-2026-12.md`，未写入 `research/` 目录。原因经核实：`research/` 是 `forma-print` 专用的离线 RAG 语料库，受 `research/scripts/validate_kb.py`（5 阶段校验、5 MiB 体积上限、严格 JSON Schema 与 SQLite 索引一致性）约束；同时 `package.json` 的 `"files"` 已显式包含 `"!docs/research/**"`（并由 `crates/forma-fea/tests/e2e_fea.rs` 自动化测试守卫），因此内部调研文档不会被打入 `forma-3d` npm 包。

---

## 1. 核心结论与排序摘要

**核心判断**：在 `forma-cfd`（31,883 LOC）刚刚完成纯 Rust 网格生成、无 GPU 绘图/切片、Roache GCI、MMS 自校验与单轮参数扫描验证的当下，**`forma` 仓库下一阶段最适合切入的主方向是 `#1 forma-fea`（纯 Rust 结构力学与稳态固体热传导有限元 Optional Addon），并在其 Phase 0 顺势将 `forma-cfd` 中已验证的非 CFD 仿真底座抽成轻量共享层。**

| 排序 | 候选方向 | 定位 | 核心依据 |
|---:|---|---|---|
| **#1（首选）** | **`forma-fea`（结构静力学 + 稳态固体热传导 + 可选低阶模态 FEA Addon）** | **立即切入主线** | 复用 `forma-cfd` 约 65%–75% 的非求解器工程基础设施（约 11k–13k LOC）；天然契合水密 `f64` 多面体内核（无需 NURBS）；补齐 `forma-print` 功能件强度校核与 `forma-cfd` 固体导热（未来 CHT）的双重缺口；具备与 `forma-cfd` 同等级的解析解 / NAFEMS / MMS / GCI 离线硬验收能力；与上游 `wrong-nebula/forma` 当前并发 PR 零冲突。 |
| **#2（次选 / 破圈备选）** | **`forma-sim`（机器人与具身智能仿真资产管线：`URDF` / `MJCF` / `USD Physics`）** | **若优先外部生态破圈则选此项** | 与 2026 具身智能 / RL 仿真需求高度契合；直接发挥水密多面体在 Mirtich 精确惯性张量、凸分解碰撞体、关节扫掠自碰撞校验上的优势；可同步产出 `URDF`/`MJCF`/`.usda` 并复用凸分解与 `.usda` 能力反哺 `forma-ue`。短板是无法复用 `forma-cfd` 的体网格与 PDE 基础设施，且本身不含动力学接触求解器。 |
| **#3（并行轻量补强）** | **`forma-print` 账面缺口补齐 + `@forma-3d/print` WASM + Core `assert` 空间契约** | **小步并行 / 优先对齐上游** | 现有 3D 打印用户转化最短；`@forma-3d/print` WASM 能与 `Shpigford/nurb`（Python/OCCT ~45s 冷启动桌面端）拉开部署形态差距；`assert`（含 `swing_clear`/`slide_clear`）同时服务一体打印（PIP）与机械/机器人装配。需先同步 `upstream/main` 避免与上游 `#348`/`#353`/`#329` 撞车。 |
| **#4（延后）** | **`forma-ue`（UE 5.4–5.6 / OpenUSD 静态网格管线）** | 延后 / 借力上游 `#87` | UE Interchange glTF 对 `UCX_`/`UBX_` 碰撞与 LOD 支持版本分化且脆弱；UE5 自带 Nanite/Lumen/Auto Convex Collision 削弱了纯白模管线的刚性拉动；纹理/材质/绑定又明确在 Forma 边界之外。 |
| **#5（延后）** | **`forma-cfd` v3（RANS 湍流 / 多相流 / 多方言 OpenFOAM）** | 依 ADR-0004 暂缓 | 现有 `tet.rs` 无边界层棱柱膨胀层（prism layer），硬上 RANS 会撞上 3–5× 复杂度与收敛调参泥潭，且 ADR-0004 已明确裁决暂缓；先做 `forma-fea` 反而是未来做 CHT 共轭传热的更稳跳板。 |
| **#6（不单独成项）** | **纯底座重构（无第二消费者前先抽 `forma-mesh`）** | 合并为 `#1` 的 Phase 0 | 缺少真实第二消费者前盲目抽象容易过度设计；应由 `forma-fea` 驱动抽取真正共享的体网格、绘图、TOML、GCI/MMS 接口。 |
| **#7（轻量化配方）** | **`forma-ecad`（KiCad 协同）及其他垂类（光学/声学/渲染器）** | 降级为小工具或延后 | KiCad 9 已自带 `kicad-cli pcb export glb`，适合未来作为 `forma-print` 的 `.kicad_pcb` 外壳生成配方；光学受多面体面片法向不连续限制；渲染器/绑定已明确定位为外部 Companion App。 |
| **明确避坑** | **`forma-cam`（CNC 减材机加工 DFM 与刀路）** | **当前内核下不立项** | 直接撞上 `forma-core` 仅输出平面多边形 STEP（无解析圆柱面/NURBS）的底层天花板：CNC CAM 无法识别孔轴心，圆弧插补 `G02/G03` 退化为碎片化 `G01`。 |

---

## 2. 仓内现状与真实资产核查（源码实证 vs 文档蓝图）

本节所有结论均基于仓内源码直接核实，并标出文档/蓝图与当前代码的真实偏差。

### 2.1 架构约束与零膨胀边界 `[源码实证]`

1. **Workspace 隔离机制**（`Cargo.toml:1-24`）：
   - `workspace.members` 共 8 个 crate：`forma-core`、`forma-lang`、`forma-cli`、`forma-mcp`、`forma-server`、`forma-wasm`、`forma-print`、`forma-cfd`。
   - `default-members` 仅包含前 4 个核心 crate；`forma-print`、`forma-cfd`、`forma-server`、`forma-wasm` 均被排除在外，确保默认 `cargo build --release` 维持 core `0 bytes` 增量。
   - 全仓许可为 `GPL-3.0-or-later`（`Cargo.toml:24`），CI 强制三平台（Ubuntu/macOS/Windows）全 workspace 测试、Clippy `-D warnings`、WASM 构建与 `scripts/check_local_paths.py` 路径守卫（`.github/workflows/ci.yml:16-101`）。
2. **极简依赖纪律**（`crates/forma-core/Cargo.toml:8-12`、`crates/forma-print/Cargo.toml:13-18`、`crates/forma-cfd/Cargo.toml:13-18`）：
   - `forma-core` 仅依赖 `serde`、`serde_json`、`thiserror`、`smallvec` 四个基础 crate。
   - `forma-print` 与 `forma-cfd` **均未引入任何额外第三方 Cargo 依赖**（`0` 新增外部 crate），所有几何、BVH、网格划分、线性求解、ZIP/Deflate、PNG/SVG、TOML 解析全部纯 Rust 手写实现。
3. **CLI 统一分发与 MCP Token 预算**：
   - `crates/forma-cli/src/main.rs:61-110` 已实现通用的 Git 风格外部插件分发（`forma <subcmd>` 自动查找同目录或 `PATH` 上的 `forma-<subcmd>`），仅第 100 行的未安装提示文案硬编码了 `matches!(subcmd, "cfd" | "print")`，新增 `forma-fea` 或 `forma-sim` 只需极小改动即可无缝支持 `forma fea ...` / `forma sim ...`。
   - **文档与源码偏差 #1（MCP Token 预算）**：`CONTRIBUTING.md:28` 仍写核心 `forma-mcp` 低于 `800 o200k tokens (currently 723)`，而 `AGENTS.md:9` 与 `crates/forma-mcp/src/main.rs:1` 实际已演进为 `~1,000 o200k tokens`（4 个工具：`eval`、`inspect`、`tx`、`export`，`eval` 描述内嵌 `SPEC_PIPE`）。插件 MCP 严格保持独立 opt-in：`forma-print --mcp` 为 4 工具 `391` tokens（`crates/forma-print/src/mcp.rs:1-81`），`forma-cfd --mcp` 为 4 工具 `~360` tokens（`crates/forma-cfd/src/mcp.rs:1-85`）。

### 2.2 全仓代码体量与真实落地能力盘点 `[源码实证]`

通过 `wc -l` 统计全仓 Rust 源码共 **`77,142` 行**，按模块盘点实际能力与未闭环缺口如下：

| Crate | 源码规模 | 已落地核心能力（源码核实） | 真实缺口 / 与蓝图偏差（源码核实） |
|---|---:|---|---|
| `forma-core` | 25,380 LOC | `PolyMesh` 双精度多面体内核、BVH 局部化 CSG 布尔与自交检测（`boolean.rs:3753`）、`bevel_edges_with_warning`（`ops.rs:290`）、Catmull-Clark `subsurf`、Surface Nets `remesh`、Link-Condition QEM `decimate`、`bisect_mesh`、`solidify_mesh`、弯曲/扭转/曲线/晶格 `deform`、LSCM `unwrap`、特征编译 `extract_features`（平面/圆柱孔轴/对称性/射线壁厚 `WallThicknessReport`，`features.rs:15-63`）、`MeshInvariants` 与 Layer A `lint` + 成对接触图（`invariants.rs:32-617`、`spatial.rs:590-780`）、零 GPU 4 视图 PNG 与工程图 SVG（`render.rs:816-1495`）、多格式导入导出（`.glb`/`.obj`/`.stl`/`.3mf`/`.step`/`.svg`/`.blend`）。 | 1. **STEP 导出为纯平面多面体**（`export.rs:1485-1760`）：所有曲面以平面 `PLANE` + `LINE` 写入 `MANIFOLD_SOLID_BREP` / `BREP_WITH_VOIDS`，**无** `CYLINDRICAL_SURFACE` / `B_SPLINE_SURFACE`。<br>2. `MeshInvariants` 无质心与 3×3 惯性张量字段（`invariants.rs:32-56`）。<br>3. `render.rs:843-888` 仅有 7 个视角，**未实现** `contribute/craftsmanship.md:44-46` 中的 `mode="section\|wire\|scale"`。<br>4. `invariants.rs:582-594` 的 `THIN_WALL` 仍用全局 `wall_proxy`，未接入 `features.rs` 局部射线壁厚（注：上游 PR `#348` 已在推进）。 |
| `forma-lang` | 3,364 LOC | `Forma-Pipe` 与 `Forma-DSL` 双解析器、事务回滚、`units(...)`、**`def` 参数化宏**（`pipeline.rs:700`）、**`[e for i in range(n)]` 列表推导**（`pipeline.rs:1050-1144`）、**`gear(...)`**（`pipeline.rs:397,550`）、**`| tag(name, faces=...)`**（`pipeline.rs:585,598`）、`group`/`inst` 场景图实例化、按需加载 5 个 `spec_topic`（`deform`/`curves`/`uv`/`remesh`/`scene`）、GBNF 约束解码文法。 | **未实现** `contribute/craftsmanship.md` 中的：`assert` 空间契约（`clearance`/`connected`/`grounded`/`section_loops`）、无状态关节扫掠碰撞（`swing_clear`/`slide_clear`）、`inspect(topic="stdlib")` 懒加载工业设计配方库。 |
| `forma-cli` / `forma-mcp` / `forma-wasm` | 2,742 LOC | `forma-cli` 含 `eval`/`lint`/`render`/`draw`/`inspect`/`spec` 与 addon 分发；`forma-mcp` 支持单轮融合 `eval(out=[...])`、内联 PNG 返回、JSONL 日志（`--log`）；`forma-wasm` 具备近乎完整的核心 C-ABI 对等（`eval`/`inspect`/`inspect_part`/`sync_status`/`lint`/`tx`/`export` 单件与整场景/`features`/`invariants`/`units`/`insert_asset`，`crates/forma-wasm/src/lib.rs:130-832`）。 | `forma-mcp` 仅暴露 `tools` 能力（`crates/forma-mcp/src/main.rs:617`），尚未实现零 tool-token 的 MCP `prompts`/`resources`；无 `forma doctor` 命令；`forma-wasm` 不含 addon（无 `@forma-3d/print` 等）且不支持本地 `.blend` 桥接。 |
| `forma-print` | 13,773 LOC | Tier 1 实装：`bvh.rs`、`dfm.rs`（5,449 LOC，9 项纯 Rust DFM 检查：`watertight`/`build_volume`/`overhangs`/`floating_islands`/`bridges`/`wall_thickness`/`bed_adhesion`/`clearance`/`material_and_swaps`，见 `dfm.rs:186-198`）、`profiles.rs`（18 台打印机、9 种材料、6 种 M2–M5 热熔螺母）、`orient.rs` 自动摆盘、`heatmap.rs` 4 视图热力图 PNG、`export_3mf.rs` 纯 Rust RFC-1951 Deflate 多色 `.3mf`（含 Bambu/Orca/Prusa Metadata 与缩略图）+ mm `.step`、CLI（`check`/`orient`/`export`/`profiles`）与 4 工具 `--mcp`。 | **文档与源码偏差 #2（重要发现）**：`contribute/forma-print.md:128-135` 将 `fasteners.rs`（ISO 273/4762/DIN 974-1）、`gate.rs`（`spec.json` 门禁与主动孔径探针）、`check_self_intersections` 集成、`--verify-roundtrip` + `manifest.json` 标为“Tier 1 Shipped”，但**上述文件与功能均未存在于当前 `crates/forma-print/src/`**（仅 10 个 `.rs` 文件）。`research/rag/forma_print_kb.sqlite` 亦完全独立于 Rust 代码运行。Tier 2/3（SLA 吸盘/抽壳、2D 排料、自动拆分燕尾槽、PIP 铰链、WASM、本地切片器 CLI、LAN 下发）全部未实现。 |
| `forma-cfd` | 31,883 LOC | PR #24 刚合入完整 v1+v2：~12 行极简 `Case Spec` + `Fluid Presets` + `SPEC_CFD`、无依赖 `toml_lite`、`Forma-Pipe` `Boundary Patch` 绑定、长边预细分 + 结构化矩形/5-block O-grid 管网 + **纯 Rust 3D Bowyer-Watson Delaunay 四面体网格器**、质量门与回退包、3D 不可压层流 + 强迫对流 FVM `Screening Solver`（含非结构化 tet 求解与封闭移动壁面）、单一来源 `Physics Hook` 三端编译（Rust / Fluent MPI C UDF / OpenFOAM `coded*`）、离线 UDF 静态检查、Fluent/OpenFOAM 导出与验证桥、纯 Rust SVG/PNG 图表与 2D 场切片、3 级 Roache `GCI`、`MMS` 工具包、单轮 `Parametric Sweep`、4 工具 `--mcp`。 | 已通过 10 项离线定量 V&V（Poiseuille $\Delta P$ 误差 `1.29%`、加热管道能量误差 `0.0000%`、热/动量 MMS 精度阶 $p=2.006/2.042$、Roache GCI `<5%`、Ghia 顶盖驱动空腔、Thermal Graetz $Nu$、后向台阶重附长度 `2.823`，`crates/forma-cfd/README.md:37-49`）。明确边界（`ADR-0004`）：仅覆盖层流内部流与强迫对流（$Re \le 2300$），不含 RANS 湍流、边界层棱柱膨胀层、多相流或固液共轭传热（CHT）。 |

### 2.3 `forma-cfd` 沉淀出的高价值可复用工程底座 `[源码实证]`

PR #24 不仅是 CFD 插件，客观上已经为仓库沉淀了一套约 **11,000–13,000 LOC**、零新增外部依赖、经过严格 V&V 验证的通用纯 Rust 物理仿真工程底座：

| `crates/forma-cfd/src/` 模块 | 行数 | 当前职责 | 跨领域复用度（特别对 FEA / 仿真） |
|---|---:|---|---|
| `mesher/subdivide.rs` | 814 | 水密表面长边预细分，100% 保持 `Boundary Patch` 标签与面积（支持 CSG 布尔后高纵横比条带，`mesher_tests.rs:60-118`） | **极高**：任何 3D 四面体化前的必备几何预处理 |
| `mesher/tet.rs` | 1,705 | 纯 Rust 3D Bowyer-Watson Delaunay 四面体网格器（Poisson-disk 表面点调节、BCC 内部布点、广义卷绕数内外判别、Steiner 细化、2-3/3-2 双星翻转、内部平滑、3 层 Patch 投影）；已通过矩形通道、$L/D=10$ 圆管与非凸布尔 T 型三通测试（`mesher_tests.rs:292-375`） | **极高**：四面体拓扑 `[v0,v1,v2,v3]` 在每条唯一边插入中点即可 $O(E)$ 升阶为 FEA 所需的 `C3D10` 二次四面体；亦可用于 MuJoCo `<flexcomp>` 软体 |
| `mesher/structured.rs` | 1,015 | 规范长方体与 5-block O-grid 圆柱体结构化六面体网格 + `SurfaceIndex`（Van Oosterom–Strackee 精确立体角广义卷绕数与最近面查询，`structured.rs:46-148`） | **高**：`SurfaceIndex` 可直接用于 `C3D10` 边界中点贴曲与任意体素/凸分解内外测试；结构化六面体可直接生成 FEA `C3D8`/`C3D20` 基准网格 |
| `mesher/quality.rs` & `volume_mesh.rs` | 1,067 | 面中心拓扑 `VolumeMesh` IR 与质量门；`tet_quality_ratio`（无量纲均值比质量指标，`tet.rs:1612-1631`） | **高**：体积校验、Patch 面积守恒校验、质量门+回退包范式可直接复用 |
| `patches.rs` | 446 | `Forma-Pipe` 脚本评估 + `| tag(...)` / `FaceSelector`（支持 `\|`, `&`, `!`）无重叠边界面绑定 | **极高**：FEA 的固定支座/压力面/热流面与 CFD 的进出口/壁面在几何绑定层完全同构 |
| `toml_lite.rs` | 854 | 零依赖纯 Rust TOML 子集解析器，输出 `serde_json::Value` | **100% 通用**：适用于任意下一代 Addon 的 `Case Spec` / `Robot Spec` |
| `charts.rs` & `slice.rs` | 4,094 | 零 Python 零 GPU 的 SVG/PNG 绘图引擎（含内置 5×7 位图字体、RFC-1950/1951 PNG 编码器、收敛曲线、A/B 对比柱图、Sweep 趋势图）与 2D 截平面 Viridis/Turbo 伪彩热图 | **极高**：FEA 的应力/位移/温度截面云图、GCI 收敛图、参数扫描 Pareto/趋势图几乎开箱即用 |
| `gci.rs` & `mms.rs` | 1,972 | 3 级 Roache/Celik (2008) 网格收敛指数核心算子（`compute_roache_gci` 与物理方程无关）+ `ExactScalarField` MMS 误差范数（$L_1/L_2/L_\infty$）与观测精度阶 `observed_order` | **极高**：可直接复用于结构静力学/热传导的离线数学 V&V 与 `--gci` 网格无关性验证 |
| `sweep.rs` & `physics_hook.rs` | 2,365 | 单轮参数扫描编排（跨 `Forma-Pipe` 几何标量、边界条件、Hook 参数）+ 声明式数学表达式 IR 零分配求值器 | **极高**：直接支撑 FEA 厚度/筋高/载荷单轮参数扫描与空间变化载荷/热源表达式 |
| `bridge.rs` & `mcp.rs` & `spec_doc.rs` | 1,548 | 离线优先的 `DryRun`/`Local`/`Docker`/`Ssh` 外部参考求解器验证桥 + 4 工具 ~360-token MCP 模板 + ~350-token 零样本 `spec` 命令 | **极高**：可直接映射为 CalculiX (`ccx`) / Elmer / MuJoCo 验证桥与统一 Agent 交互协议 |
| `solver.rs`（线性代数部分） | 2,695（子集） | 预计算 `CsrPattern` 稀疏矩阵结构与纯 Rust `SGS-PCG` / `BiCGSTAB` 迭代求解器（`solver.rs:165-220`） | **中等（需升级）**：CSR 骨架可复用，但结构弯曲问题高条件数需升级为 3×3 块预条件 PCG 或纯 Rust 稀疏直接法 `LDL^T`（详见第 4 节） |

### 2.4 分叉关系与上游 `wrong-nebula/forma` 动向 `[源码实证 + GitHub 实查]`

通过 `git remote -v`、`git status` 与 `gh issue/pr list -R wrong-nebula/forma` 核实：
- 本仓库 `origin`（`GoooIce/forma`）已走出清晰差异化路线：PR #9 解决跨平台原生分发，PR #24 落地 31.9k LOC 的 `forma-cfd`。
- 上游 `wrong-nebula/forma` 当前极其活跃，正在集中消化核心引擎与既有蓝图 PR，包括：`#348`（局部壁厚 lint）、`#353`（JSON 打印机配置）、`#329`（`section|wire|scale` 渲染模式）、`#322`（全边多段倒角）、`#258`（曲面工具模糊测试）、`#338`（DXF/PDF 导出提案）、`#271`（核心 `.usda` 提案）、`#264`（`forma-trace` 光学提案）、`#249`（`forma-rig` 绑定提案）、`#354`（凸包与 2D 偏置）。
- **战略含义** `[工程判断]`：若本仓库此刻把主要精力投入核心算子改造或 `forma-print` 零碎参数调整，与上游发生代码重叠和合并冲突的概率较高；相反，依托 `forma-cfd` 已建立的纯 Rust 工程仿真技术栈向相邻高价值物理/仿真领域延展，既保持与上游的低冲突，又能形成不可替代的仓库特色。

---

## 3. 候选方向系统性评估（外部一手信源核查 + 结构化对比矩阵）

### 3.1 各候选方向一手事实核查与利弊剖析

#### 方向 1：`forma-fea`（纯 Rust 结构力学与稳态固体热传导有限元 Addon）
- **外部一手信源核查**：
  - **CalculiX (`ccx`)**：由 Dr. Guido Dhondt 维护的开源 3D 结构/热有限元求解器（官方站 `http://www.calculix.de` / 仓库 `https://github.com/Dhondtguido/CalculiX`），采用 `GPL-2.0-or-later` 许可（与 Forma `GPL-3.0-or-later` 兼容，且经子进程桥接解耦）。其 `.inp` 输入卡兼容 Abaqus 语法（`*NODE`、`*ELEMENT`、`*NSET`、`*ELSET`、`*MATERIAL`、`*BOUNDARY`、`*CLOAD`/`*DLOAD`/`*DSLOAD`、`*STATIC`、`*HEAT TRANSFER`），输出纯文本 `.dat` 与 `.frd` 结果文件，非常适合做纯 Rust 导出器与参考验证桥。
  - **关键数值事实（单元自锁风险）**：CalculiX 官方手册明确警告，4 节点线性四面体 `C3D4` 仅 1 个积分点，在弯曲与近不可压工况下存在严重**剪切与体积自锁（shear/volumetric locking）**，过刚而不适合作为通用结构计算单元；工业自动四面体网格的基准单元是 **10 节点二次四面体 `C3D10`**（4 积分点，可准确捕捉弯曲应力梯度并快速收敛至 **NAFEMS LE10** 基准点 D 应力 `5.38 MPa`）。
  - **其他开源参考求解器**：Elmer FEM（`https://github.com/ElmerCSC/elmerfem`，GPL-2.0，`.sif` + 多文件网格，支持导入 `.inp`/`.msh`）、Code_Aster（EDF，GPL-2.0，`.comm` + MED 格式，依赖较重）、FEBio（`https://github.com/febiosoftware/FEBio`，源码 MIT，偏生物力学 `.feb` XML）。综合通用机械结构/热生态、输入卡简洁度与轻量 CLI 易用性，**CalculiX `.inp` 是第一参考导出目标**，Elmer/Gmsh `.msh` 可作为后续扩展。
  - **生态空白度**：Rust 侧已有高性能数值基础库如 `fenris`（`https://github.com/InteractiveComputerGraphics/fenris`）与 `faer`，Agent 侧出现过若干封装外部 `Gmsh + CalculiX` 的 MCP 壳工具（如 `@casys/mcp-calculix`）；但**不存在**零外部依赖、纯 Rust、把“参数化 CAD (`Forma-Pipe`) → 自动二次四面体网格 → 亚秒级内置 `Screening Solver` → 3 级 Roache GCI → 单轮尺寸/拓扑参数扫描 → 零 GPU 应力/温度云图 → CalculiX `.inp` 工业复核导出”融合在单二进制与 ~350-token MCP 里的工具链。
- **与 Forma 内核契合度**：**极高**。有限元网格天然以水密 `f64` 多面体为输入，完全不依赖 NURBS/解析曲面；`Forma-Pipe` 的 `| tag("fixed", faces="min_x")` 与 `| tag("load", faces="max_z")` 可无改动直接绑定载荷与约束面。
- **真实风险（需正面应对）**：
  1. **严禁用 `C3D4` 充数**：必须在 MVP 即实现 `C3D10`（由 `tet.rs` 每条边生成唯一中点并建立 10 节点单元连接表）+ 规范盒/管上的 `C3D8`/`C3D20`；
  2. **薄壁带孔件的体网格保真**：`tet.rs` 尚需补充对薄壁与小螺栓孔（特征边保留、壁厚方向至少 2 层单元检查）的压测与强化，并在质量门触发时回退输出多区域 STL + Gmsh `.geo` / CalculiX 网格脚本；
  3. **细长弯曲件线性求解器条件数**：3D 弹性每个节点 3 DOF，细长悬臂梁刚度矩阵条件数随 $(L/t)^4$ 增长，单纯标量 `SGS-PCG` 会收敛极慢。筛查规模（通常 3k–30k DOFs）需引入 **3×3 块预条件 PCG（Block-SSOR/Block-IC）** 和/或 **纯 Rust 稀疏直接法（Reverse Cuthill-McKee 重排 + 稀疏 Cholesky `LDL^T`）**，避免出现迭代不收敛的体验黑洞。

#### 方向 2：`forma-sim`（机器人与具身智能仿真资产管线：`URDF` / `MJCF` / `USD Physics`）
- **外部一手信源核查**：
  - **MuJoCo MJCF**（官方文档 `https://mujoco.readthedocs.io/en/stable/XMLreference.html`）：视觉可用任意 `.obj`/`.stl`，但物理碰撞仅支持凸包（concave 物体必须分解为多个凸 `<geom type="mesh">`）；`<mesh inertia="exact">` 使用散度定理精确计算体积与惯性张量，但**严格要求网格水密且法向一致**，否则编译报错；默认单位为米（与 Forma 默认 `Unit::Meter` 完全一致）。
  - **ROS URDF**（官方规范 `http://wiki.ros.org/urdf/XML`、`link` / `joint`）：要求显式填写 `<inertial>`（质量、质心、6 分量惯性矩阵 $I_{xx}, I_{xy}, I_{xz}, I_{yy}, I_{yz}, I_{zz}$），LLM 手工编写 URDF 时最常见的致命错误就是惯性矩阵不满足正定性或三角不等式（$I_1 + I_2 \ge I_3$），以及视觉/碰撞坐标轴偏移或关节限位内自碰撞。
  - **OpenUSD Physics**（官方文档 `https://openusd.org/release/api/usd_physics_page_front.html`，用于 NVIDIA Isaac Sim / Newton）：核心 Schema 为 `UsdPhysics.ArticulationRootAPI`（简约坐标铰接树根）、`RigidBodyAPI`、`MassAPI`、`MeshCollisionAPI`（`physics:approximation = "convexDecomposition" | "convexHull"`）与 `RevoluteJoint`/`PrismaticJoint`。
  - **现有开源生态**：`SarahWeiii/CoACD`（`https://github.com/SarahWeiii/CoACD`，SIGGRAPH 2022 碰撞感知凸分解，C++）、`kevinzakka/obj2mjcf`（`https://github.com/kevinzakka/obj2mjcf`，Python CLI，调用 CoACD 转 MJCF）、`openrr/urdf-rs`（`https://github.com/openrr/urdf-rs`，Rust URDF 解析器）。目前生态呈明显的“CAD（Python/GUI）→ OBJ/STL → Python `obj2mjcf` → C++ `CoACD` → 手调 XML”割裂状态，尚无从参数化 CAD 直出并预验碰撞与惯性的纯 Rust 闭环。
  - **数学基础**：Brian Mirtich (1996) *Fast and Accurate Computation of Polyhedral Mass Properties* 基于散度定理与格林定理，在封闭水密多面体上仅需约 150 行纯 Rust 即可精确求出体积、质心和 3×3 惯性张量（数值精度接近机器精度 `f64`）。
- **与 Forma 内核契合度**：**极高**。水密多面体、`f64` 精度、米制默认单位、`group`/`inst` 层次结构、`features.rs` 圆柱孔轴自动提取（可辅助对齐关节轴）、`spatial::clearance` 关节扫掠碰撞检查与零 GPU 多姿态渲染天然匹配。
- **短板与约束**：无法直接复用 `forma-cfd` 占比最大的体网格/FVM/GCI/MMS 资产（约 9k LOC）；纯 Rust 做到接近 CoACD 质量的凸分解有一定几何实现工作量（先做 V-HACD 递归平面切割可行，约 800–1,500 LOC，但凸块数量略多于 CoACD）；且 `forma-sim` 本身属于**仿真资产编译器与运动学预检器**，不包含动力学接触求解器。

#### 方向 3：`forma-print` Tier 2/3 深化（延续 3D 打印垂直线）
- **外部一手信源核查**：
  - **OrcaSlicer / PrusaSlicer CLI**：两者均支持无头 CLI（如 `prusa-slicer --load config.ini --export-gcode model.3mf`、`orca-slicer model.3mf --load settings.json --export-3mf out.3mf` / `--slice`），可输出精确切片时间与耗材克重，但命令行参数语法与配置目录在不同 OS 和版本间存在差异，维护成本需通过可选 feature 隔离。
  - **竞品 `Shpigford/nurb` 演进**（`https://github.com/Shpigford/nurb`，亦见仓内 `research/reports/nurb_inspection.md`）：已演进至 `v1.17+`，采用 Python 3.13 + `build123d`/OCCT + Tauri v2 桌面端 + 15 条 B-rep 可打印性检查 + 本地切片器桥 + `nurb-benchmarks` 评测集；其在 v1.0+ **移除了独立 CLI** 且受限于 OCCT ~45s 冷启动，必须常驻后台守护进程。
- **机会与局限**：
  - **最大机会**：补齐 `forma-print` Tier 1 账面欠账（`gate.rs`、`fasteners.rs`、`check_self_intersections`、`--verify-roundtrip`），并发布 **`@forma-3d/print` WASM 包**——这是 `nurb`（重桌面/OCCT）完全做不到的零安装浏览器/Edge/Node 形态。
  - **战略局限**：上游 `wrong-nebula/forma` 正在接收 `forma-print` 相关 PR（如 `#353`），分叉上重投入 Tier 2 易产生合并摩擦；同时，3D 打印功能件用户真正进阶时，瓶颈已从“能不能打出来”转向“打出来能不能承重不断裂（`forma-fea`）”和“活动机构会不会卡死（`assert` `swing_clear`）”。

#### 方向 4：`forma-ue`（Unreal Engine 5 / OpenUSD 静态网格管线）
- **外部一手信源核查**：
  - Epic UE 5.6 Interchange 官方文档与社区实证表明：**glTF 2.0 规范未标准化 `UCX_`/`UBX_` 碰撞命名**，UE Interchange glTF 管道对 `UCX_`/`UBX_` 与原生 LOD 的支持因版本与设置而异，经常被当成普通网格或需要手动开启特定开关，运行时打包 GLB 碰撞更有已知缺陷（`contribute/forma-ue.md:37-45` 自身也记录了多条警示）；相比之下，OpenUSD（`.usda`）通过 `UsdPhysicsMeshCollisionAPI`（`convexDecomposition`/`convexHull`）与 `variantSet "LOD"` 的契约更规范，但 Socket 导入仍存在版本差异。
- **评估结论**：与 `forma-fea` / `forma-sim` 相比，UE5 资产管线面临三个结构性弱点：① UE5 自身已内置 Auto Convex Collision、Lightmap UV 生成器与 Nanite/Lumen（在 Nanite 工作流下 LOD 链与 Lightmap UV1 均非必需）；② 游戏美术管线的真正重头是高模烘焙、PBR 纹理贴图、骨骼动画，均被 `CONTRIBUTING.md:30` 明确排除在 Forma 之外；③ 离线无 Unreal Editor 环境下难以做真实引擎端到端验证。更适合留待上游 `#87` 推进，或未来作为 `forma-sim`（共享 `.usda` + 凸分解）的轻量衍生。

#### 方向 5：`forma-cam`（CNC 减材机加工 DFM 与刀路）
- **外部一手信源核查（决定性硬约束）**：
  - **仓内源码实证**（`crates/forma-core/src/export.rs:1485-1760`）：Forma 的 STEP AP214 导出器将每个面写成平面 `PLANE` + `LINE` 边界的 `ADVANCED_FACE`，完全不包含 `CYLINDRICAL_SURFACE`、`CONICAL_SURFACE`、`TOROIDAL_SURFACE` 或 `B_SPLINE_SURFACE`。
  - **CNC CAM 行业标准核查**（ISO 10303-21 STEP AP214/AP242 规范及 Autodesk Fusion / FreeCAD CAM 工作流）：
    - 精确 B-Rep STEP 保留解析圆柱面与曲线，CAM 引擎可直接识别孔圆心/半径以生成钻孔/镗孔循环，并输出平滑的圆弧插补指令 **`G02`/`G03`**。
    - 多面体平面化（Faceted）STEP 在 CAM 中会被视为大量微细平面，无法自动识别解析圆孔轴心，轮廓刀路被迫退化为成百上千条微小直线段 **`G01`**，不仅导致控制器加减速顿挫、金属表面留下弦高棱面刀痕，还使内圆角半径检测与公差标注失真。
- **评估结论**：**明确避坑**。在纯多面体内核上做 `forma-cam` 会撞上不可绕过的物理制造天花板；若为了 CNC 去引入 OCCT 或重写 NURBS B-Rep 内核，又直接违背 Forma `~1.7 MB` / `~0.8 MB` WASM 的立身之本。仅 2D 激光/水刀切割的 DXF 导出可作为小型核心导出特性（对应上游 `#338`），不应立项完整 CNC CAM Addon。

#### 方向 6：`forma-cfd` v2/v3 深化（3D 湍流 / 共轭传热 / 多方言 OpenFOAM）
- **仓内与工程核查**：
  - `crates/forma-cfd` 刚交付 31.9k LOC，10 项离线 V&V 全部通过，`ADR-0004` 明确决定暂缓 RANS 湍流与 OpenFOAM 多方言适配，将内置求解器锁定在可解析验证的层流与强迫对流包络内。
  - 若硬上 RANS（$k\text{-}\omega$ SST / $k\text{-}\varepsilon$），必须先在 `mesher/` 中攻克各向异性**壁面棱柱膨胀层（prism boundary-layer inflation）**以控制 $y^+$，再处理刚性非线性湍流源项、壁面距离场与复杂的壁面函数，工程体量接近再写半个求解器，而最终工业级湍流仍必须交由 Fluent/OpenFOAM 复核，边际收益偏低。
  - 至于**共轭传热（CHT）**，其固体侧本质就是稳态热传导有限元/有限体积求解——先做 `forma-fea`（同时解决结构应力与固体导热），未来反而能更自然地与 `forma-cfd` 拼出单向/双向 CHT 耦合。

#### 方向 7：Core 内核深化与共享底座抽取
- **核查事实**：
  - `contribute/craftsmanship.md` 中最有价值且未在源码落地的两项是：**① `assert` 空间契约 + `swing_clear`/`slide_clear` 无状态机构扫掠**；**② 剖面/线框诊断渲染（`render.rs`）与擦边布尔诊断**。其中渲染模式（`#329`）、局部壁厚（`#348`）、全边倒角（`#322`）、曲面模糊测试（`#258`）均已在上游 `wrong-nebula/forma` 活跃推进。
  - 共享底座抽取（将 `forma-cfd` 的 `toml_lite`/`charts`/`slice`/`mesher`/`gci`/`mms` 抽成内部共享 crate）本身**不直接创造用户可见的新能力**，但作为 `forma-fea` 的前置 Phase 0 则是必要的工程防重复动作。

#### 方向 8：`forma-ecad`（KiCad 协同）及其他垂类
- **KiCad 9 核查**（`https://docs.kicad.org/9.0/en/cli/cli.html`）：KiCad 9 已弃用旧 SWIG Python 绑定，转向 IPC API（交互会话控制）与独立的 `kicad-cli`（自动化导出）；`kicad-cli pcb export glb --cut-vias-in-body` 可直接输出带完整 3D 元件模型的 `.glb`，而 Forma 核心已支持 `load("board.glb")` 与 `clearance()`。同时 `.kicad_pcb` 为纯文本 S 表达式，解析板框（`Edge.Cuts`）与安装孔并不复杂。但纯几何外壳辅助缺少强物理计算壁垒，体量适合做为 `forma-print` 下的轻量工具/配方，不宜作为独立大型垂直方向。
- **光学（`forma-trace` `#264`）/ 声学 / Companion App**：多面体面片不适合高精度折射成像光学；结构/声学特征值模态分析在 `forma-fea` 落地后可顺势扩展；PBR 渲染器与角色绑定已由 `CONTRIBUTING.md:30` 与 `ROADMAP.md:23-28` 划出核心范围。

---

### 3.2 结构化五维对比矩阵

评分标准：`1–5` 分（`5` 为最优）；标注 `[源码]`/`[外部]`/`[判断]` 来源性质。

| 候选方向 | 1. 多面体内核契合度 | 2. 仓内资产复用率 | 3. AI Agent 痛点与生态差异化 | 4. V&V 可验证性与闭环确定性 | 5. MVP 周期 / 维护风险 / 零膨胀合规 | 综合判断 |
|---|---|---|---|---|---|---|
| **`#1 forma-fea`**（结构 + 固体热传导 FEA） | **5 / 5**<br>水密 `f64` 多面体直出 `C3D10` 四面体；无需 NURBS | **5 / 5**<br>复用 `forma-cfd` ~65%–75% 非流体底座（~11k–13k LOC） | **5 / 5**<br>LLM 无法靠猜算应力/挠度；纯 Rust + GCI + Sweep + CalculiX MCP 生态空白 | **5 / 5**<br>解析梁/Lamé/Kirsch + NAFEMS LE10 + 3D MMS + Roache GCI + `ccx` 复核 | **4 / 5**<br>3–5 周 MVP；需攻克 `C3D10` + 块预条件/直接法；严格 `0 B / 0 tok` | **首选主方向**（杠杆与护城壁垒兼得） |
| **`#2 forma-sim`**（机器人 `URDF`/`MJCF`/`USD`） | **5 / 5**<br>水密多面体天然适合 Mirtich 惯性、凸分解与扫掠碰撞 | **3 / 5**<br>复用 `forma-core` + `toml_lite` + `charts`，难复用体网格/PDE 栈 | **5 / 5**<br>具身智能需求极旺；解决 URDF 惯性报错与多工具割裂痛点 | **4 / 5**<br>解析惯性精度 $<10^{-12}$ + 运动学扫掠校验；动力学仍依赖外部 MuJoCo/Isaac | **4 / 5**<br>3–5 周 MVP；纯 Rust 高质量凸分解与三 Schema 同步有中等维护成本；`0 B / 0 tok` | **最强破圈备选**（若以社区增长优先） |
| **`#3 forma-print` Tier 2 + `assert`** | **5 / 5**<br>切片与 DFM 本就面向三角多面体与毫米单位 | **4 / 5**<br>直接在 13.8k LOC Tier 1 上增量演进 | **3.5 / 5**<br>WASM 形态差异化明显，但桌面/B-rep 侧已有 `nurb` 强竞品 | **4 / 5**<br>几何探针/吸盘/拆分可确定性单测；切片器 CLI 受外部版本影响 | **3.5 / 5**<br>单点快，但与上游 `#348`/`#353` 合并冲突风险高；`0 B / 0 tok` | **并行轻量补强**（先对齐上游） |
| **`#4 forma-ue`**（UE5 / OpenUSD） | **3.5 / 5**<br>白模/模块化套件契合，但无 PBR 贴图与烘焙 | **3 / 5**<br>复用 `uv.rs`/`decimate`；需重写 MikkTSpace/QuickHull/USDA | **2.5 / 5**<br>UE5 内置 Nanite/Auto-Convex；缺纹理限制真实美术采纳 | **2.5 / 5**<br>离线难验 UE Interchange 实际导入；glTF 碰撞在 UE 5.4–5.6 脆弱 | **3 / 5**<br>跨 UE 版本契约易漂移；上游 `#87` 已立项；`0 B / 0 tok` | **延后**（未来可复用 `forma-sim` 底座） |
| **`#5 forma-cfd` v3**（湍流/CHT） | **4 / 5**<br>多面体可做体网格，但缺壁面棱柱膨胀层 | **5 / 5**<br>原地扩展 | **3 / 5**<br>v2 已满足 Agent 筛查闭环；工业湍流仍需 Fluent/OpenFOAM | **3 / 5**<br>RANS 缺乏解析解，高度依赖实验/外部求解器对比 | **2 / 5**<br>周期长、调参风险高，且违背 ADR-0004 边界 | **延后**（待 v2 真实反馈） |
| **`#6` 纯底座重构** | **4 / 5**<br>纯工程治理 | **5 / 5**<br>整理 `forma-cfd` 与 `forma-core` | **1.5 / 5**<br>无直接外部用户可见增量 | **4 / 5**<br>靠回归测试保障 | **4 / 5**<br>易陷入过早抽象 | **并入 `#1` Phase 0** |
| **`#7 forma-ecad`**（KiCad 外壳协同） | **4 / 5**<br>适合外壳布尔与干涉检查，但不导入 STEP/VRML | **3.5 / 5**<br>复用 `load(.glb)` + `clearance` + `forma-print` | **3 / 5**<br>对创客实用，但偏局部工作流整合 | **3.5 / 5**<br>几何干涉可测，无电路物理闭环 | **4.5 / 5**<br>体量小，适合作为配方/子功能 | **降级为小特性** |
| **`#8 forma-cam`**（CNC 机加工） | **1 / 5**<br>撞上平面化 STEP 无解析圆弧的内核硬墙 | **2 / 5**<br>无法直接产出合格 CNC B-Rep | **2 / 5**<br>机加工强依赖 Fusion/OCCT 解析几何，多面体输出不可用 | **2 / 5**<br>弦高误差导致孔径与圆角检验失真 | **1.5 / 5**<br>若强做需重写 B-Rep 内核，破坏 1.7 MB 架构宪法 | **明确避坑** |

---

## 4. 面向 `#1 forma-fea` 的务实落地路线图

### 4.1 架构对齐原则（复用 ADR-0003 / ADR-0004 范式）

1. **Zero-Bloat 严格合规**：新增 `crates/forma-fea`（加入 `Cargo.toml` `workspace.members`，排除出 `default-members`；`0` 新增外部 Cargo 依赖；`0 bytes` / `0 tokens` 影响核心 `forma`/`forma.wasm`/`forma-mcp`）。
2. **统一 CLI / MCP 契约**：
   - CLI 通过 `forma-cli` 既有分发机制接入 `forma fea spec|run|sweep|inspect|export|compare|verify`（只需把 `crates/forma-cli/src/main.rs:100` 的提示白名单补上 `"fea"`，约 1 行改动）。
   - Opt-in `forma-fea --mcp` 维持 **4 工具 `<= 380 o200k` tokens**（`fea_run`、`fea_inspect`、`fea_compare`、`fea_materials`），并提供 ~350-token 的 `forma-fea spec` 零样本指南。
3. **~12 行极简 `Case Spec` 体验**：延续 ADR-0004 的零样板设计，内置工程材料预设（`steel_a36`、`al_6061_t6`、`ti_6al_4v`、`pla_fdm`、`petg_fdm`、`abs_fdm`、`pa_cf`——直接联动 `forma-print` 材料体系，含弹性模量 $E$、泊松比 $\nu$、密度 $\rho$、屈服强度 $\sigma_y$、导热系数 $k$、热膨胀系数 $\alpha$），允许 Agent 在一轮内完成几何构建、载荷绑定、GCI 校验与厚度参数扫描：
   ```toml
   name = "l_bracket"
   unit = "mm"
   geometry = '''
   bracket = box(80, 30, 8) | add(box(8, 30, 60), at=(-36, 0, 26))
     | tag("fixed", faces="min_x") | tag("load", faces="max_x")
   '''
   material = "al_6061_t6"
   charts = "auto"
   [bc.fixed]
   ux = 0.0; uy = 0.0; uz = 0.0
   [bc.load]
   fz = -500.0   # 总载荷 500 N（自动按面积均匀分配或节点等效力分配）
   ```

### 4.2 是否需要抽取共享基础设施？（按“双消费者触发”做最小抽取）

**建议：不要大拆 `forma-core`，而在 `forma-fea` 的 Phase 0 引入一个仅面向 Opt-in 仿真 Addon 的内部共享 crate `crates/forma-cae`（排除出 `default-members`，`0 bytes` 核心影响）。**

- **抽什么（已被 `forma-cfd` 与 `forma-fea` 双重验证的纯通用层）**：
  1. `toml_lite`（零依赖 TOML 解析器，854 LOC）
  2. `vec3` 与基础线性代数工具（含 `CsrPattern` 与求解器模块）
  3. `patches` 中的几何评估与 `FaceSelector`/Tag 绑定基础结构（将 CFD 专属 `PatchKind` 泛化为泛型元数据）
  4. `mesher` 中的 `subdivide_long_edges`、`SurfaceIndex`、3D Bowyer-Watson Delaunay `tet` 原始四面体生成器（输出 `(points, tets, boundary_tris_with_patch)`，由 `forma-cfd` 装配成面中心 `VolumeMesh`，由 `forma-fea` 升阶成节点型 `C3D10` 网格！）
  5. `charts`（PNG/SVG 引擎、残差/对比/Sweep 图表）与 `slice`（2D 截面云图基础渲染）
  6. `gci` 核心 Roache/Celik 数学算子与 `mms` 误差范数/观测阶函数
  7. `bridge` 通用外部命令计划与 `DryRun`/`Local`/`Docker`/`Ssh` 执行骨架
- **不抽什么**：`CaseSpec` 物理字段、FVM SIMPLE 求解器、Fluent/OpenFOAM 导出器、UDF 代码生成与静态检查留在 `crates/forma-cfd`；FEM 单元装配、材料库、CalculiX `.inp`/`.frd` 留在 `crates/forma-fea`。
- **收益**：`forma-cfd` 全部 10 项 V&V 与 E2E 测试原样全绿即可验证抽取零回归，同时 `forma-fea` 省去约 10k LOC 重复代码维护。

### 4.3 分阶段 MVP 路线图与硬性止损门控

#### Phase 0：共享仿真层抽取与 `tet` 薄壁压测（~3–5 天）
- 抽取 `crates/forma-cae`（排除出 `default-members`），`cargo test --locked --release -p forma-cfd` 全绿。
- **关键风险前置验证（止损门控 #1）**：用现有 `tet` 网格器实测 4 类典型机械零件——悬臂梁、带中心圆孔拉伸板、带 4 螺栓孔 L 型支架、带倒角散热片——验证 `tet` 在非凸带孔薄壁件上的体积误差、Patch 面积保真度与边长质量；若薄壁/小孔处 Poisson-disk 点调节抹平了孔边，先修补特征边锁定（sharp-edge & patch-boundary preservation）再进入求解器开发。

#### Phase 1：纯 Rust 节点型 `C3D10` 网格与线弹性 + 稳态热传导核心求解器（~1.5–2 周）
- **单元升级**：由 `C3D4` 拓扑 $O(E)$ 生成无重复中边节点的 **`C3D10`（10 节点二次四面体，4 点 Gauss 积分）**，支持在曲面边界上向 `SurfaceIndex` 投影贴合（保持 Jacobian 行列式全正校核）；同步支持规范矩形域上的 `C3D8`/`C3D20` 六面体单元作为对照基线。
- **线性求解器策略（防病态收敛）**：
  - 小中规模筛查网格（DOFs $\le 25{,}000$，约 1,500–4,000 个 `C3D10` 单元）：优先提供 **纯 Rust RCM 重排 + 稀疏 Cholesky（`LDL^T`）直接求解器**，对细长悬臂梁等高条件数弯曲问题一步出精确解、零迭代发散风险；
  - 更大规模网格：提供 **3×3 块 SSOR 预条件 PCG（Block-SSOR PCG）**（热传导标量场直接用标量 SGS-PCG）。
- **物理内核（v1 边界）**：
  1. 3D 各向同性线弹性静力学（位移 $\mathbf{u}$、应变 $\boldsymbol{\varepsilon}$、Cauchy 应力 $\boldsymbol{\sigma}$、von Mises 等效应力 $\sigma_{\text{vM}}$、主应力、安全系数 $SF = \sigma_y / \sigma_{\text{vM}, \max}$、柔度/质量）；
  2. 3D 稳态固体热传导（温度 $T$、热通量 $\mathbf{q} = -k\nabla T$、对流边界 $h(T - T_\infty)$、体热源 $q'''$）；
  3. 单向热-结构耦合（将稳态温度场 $\Delta T$ 转为热应变 $\alpha \Delta T \mathbf{I}$ 计算热应力）；
  4. **诚实越界告警**：当 $\sigma_{\text{vM},\max} > \sigma_y$（进入塑性屈服）、最大主应变 $> 2\%$（进入大变形几何非线性）或单壁厚不足 2 层单元时，在紧凑诊断输出中强制发出告警，提示使用参考求解器做非线性复核。

#### Phase 2：离线数学与经典文献 V&V 门禁（~4–5 天，对应 ADR-0004）
必须全部 100% 离线通过 `cargo test --locked --release -p forma-fea`：

| V&V 基准 | 目标物理 | 验收标准（参考值） |
|---|---|---|
| **VV-1：3D 悬臂梁端部弯曲**（$L/H = 10$） | 线弹性弯曲（专验抗剪切自锁） | `C3D10` 端部挠度与根部弯曲应力相对 Timoshenko 梁解析解误差 **`< 2%`**（并设负向对比测试证明若误用粗 `C3D4` 误差显著放大） |
| **VV-2：Lamé 厚壁圆筒内压** | 3D 轴对称径向/环向应力 | 环向应力 $\sigma_\theta(r)$ 与径向位移相对解析解误差 **`< 2%`** |
| **VV-3：Kirsch 带圆孔无限大板拉伸**（大板宽比 $W/D \ge 10$） | 孔边应力集中 | 孔边应力集中系数 $K_t$ 逼近理论值 `3.0`（有限宽修正误差 **`< 3%`**） |
| **VV-4：NAFEMS LE10 厚椭圆板均布受压** | 国际标准 FEA 基准 | 基准点 D 处 $\sigma_{yy}$ 相对官方标准 **`5.38 MPa`** 误差 **`< 3%`** |
| **VV-5：3D 线弹性 + 3D 稳态热传导 MMS** | 离散化代码验证 | 3 级加密网格观测空间精度阶：位移 $L_2$ 阶 $p \ge 2.5$（理论 3）、应力/热通量 $L_2$ 阶 $p \ge 1.7$（理论 2） |
| **VV-6：单向热膨胀约束杆** | 热-结构耦合 | 全约束温升杆轴向压应力 $\sigma = -E \alpha \Delta T$ 相对解析解误差 **`< 0.1%`** |
| **VV-7：3 级 Roache GCI** | 网格无关性自动化 | `GCI_fine < 5%`，`gci_report.json` 与紧凑文本摘要完整落盘 |

#### Phase 3：CalculiX (`ccx`) 参考求解器导出器、零 GPU 可视化、参数扫描与 Opt-In MCP（~1 周）
- **CalculiX 导出与验证桥 (`export_calculix.rs` + `bridge.rs`)**：
  - 导出标准 `.inp`（`*NODE`、`*ELEMENT, TYPE=C3D10`、`*NSET`/`*ELSET` 按 `Boundary Patch` 命名、`*MATERIAL`/`*ELASTIC`/`*CONDUCTIVITY`/`*EXPANSION`、`*BOUNDARY`、`*CLOAD`/`*DSLOAD`/`*FILM`、`*STATIC` / `*HEAT TRANSFER`），内置纯 Rust 离线语法与节点编号顺序校验器（CalculiX `C3D10` 节点序有严格右手定则要求）；
  - 支持读取 CalculiX `.dat` / `.frd` 结果与内置 Screening Solver 自动对比（`forma fea compare`），以及可选的 `forma fea verify --backend calculix --mode dry-run|local|docker`。
- **零 GPU 可视化（复用 `forma-core::render` + `forma-cae::slice`/`charts`）**：
  - 变形放大云图 4 视图 PNG（将表面应力映射为 5–9 档色带材质并按比例放大节点位移后，直接调用 `forma_core::render::render_quad_png_bytes`——复用 `forma-print/src/heatmap.rs` 已验证的零重复渲染技巧！）；
  - 2D 截平面 von Mises 应力 / 温度热图 PNG/SVG；
  - 单轮参数扫描（`forma fea sweep`，如扫壁厚/筋高同时输出质量 vs 最大应力 vs 挠度 Markdown 排行表与趋势图）。
- **新增 ADR-0005**：正式记录 `forma-fea` 架构边界、共享 `forma-cae` 抽取契约、`C3D10` 选型、直接法/PCG 策略与 CalculiX 参考桥接决策。

---

## 5. 若选择 `#2 forma-sim` 的快速对照说明（决策分叉参考）

如果团队的近期核心目标不是打造“工程仿真套件（CFD + FEA）”，而是**抢占 2026 具身智能 / 机器人仿真工具链的社区声量**，则 `#2 forma-sim` 具备独立的立项合理性，最小 MVP 边界为：
1. **核心算子（零外部依赖）**：Mirtich (1996) 精确体积/质心/3×3 惯性张量 + Jacobi 特征值正定性与三角不等式校验；纯 Rust QuickHull + 递归平面切割 V-HACD 凸分解 + 原始基本体（box/cyl/sphere）自动拟合；基于 `forma-core::spatial::clearance` 的无状态关节限位扫掠自碰撞检测（`swing_clear` / `slide_clear`）。
2. **三端同步导出与离线校验**：一份 ~15 行 TOML `Robot Spec` + `Forma-Pipe` 参数化连杆 → 同步导出 `URDF`（ROS 2）、`MJCF`（MuJoCo XML + 凸包分件 `.obj`/`.stl`）与 `USD Physics .usda`（`ArticulationRootAPI` + `MassAPI` + `MeshCollisionAPI`）；可选外部 `mujoco` Python / `check_urdf` 验证桥。
3. **顺带收益**：其凸分解模块与 `.usda` 写入器可直接作为 `forma-ue` 的前置底座，且运动学扫掠碰撞模块可回流 `forma-lang` 成为 `assert swing_clear(...)` / `slide_clear(...)`。

---

## 6. 参考出处清单

### 6.1 仓内一手源码与文档
- 工作区配置与依赖边界：`Cargo.toml:1-64`、`package.json:1-89`、`.github/workflows/ci.yml:1-101`、`CONTRIBUTING.md:1-36`、`ROADMAP.md:1-28`、`GLOSSARY.md:1-79`
- 架构决策记录：`docs/adr/0001-cross-platform-native-distribution.md`、`docs/adr/0002-forma-pipe-raw-string-literals.md`、`docs/adr/0003-forma-cfd-optional-addon-and-unified-fvm.md`、`docs/adr/0004-minimalist-agent-cfd-and-self-contained-vv.md`
- 蓝图与缺口核对：`contribute/craftsmanship.md:1-52`、`contribute/forma-print.md:1-147`、`contribute/forma-ue.md:1-291`、`contribute/retopo.md:1-23`
- 核心引擎核实：`crates/forma-core/src/export.rs:1485-1760`（平面化 STEP AP214）、`crates/forma-core/src/invariants.rs:32-617`、`crates/forma-core/src/features.rs:1-100`、`crates/forma-core/src/boolean.rs:3745-3760`、`crates/forma-core/src/ops.rs:275-360`、`crates/forma-core/src/render.rs:815-910`
- 语言与入口核实：`crates/forma-lang/src/lib.rs:82-158`、`crates/forma-lang/src/pipeline.rs:397,550,585,700,1050-1144`、`crates/forma-cli/src/main.rs:61-110`、`crates/forma-mcp/src/main.rs:1-136,611-620`、`crates/forma-wasm/src/lib.rs:130-832`
- `forma-print` 与离线知识库核实：`crates/forma-print/src/lib.rs:1-350`、`crates/forma-print/src/main.rs:60-74,677-704`、`crates/forma-print/src/dfm.rs:165-310`、`crates/forma-print/src/profiles.rs:208-850`、`crates/forma-print/src/mcp.rs:1-81`、`research/README.md:1-151`、`research/scripts/validate_kb.py:25-30,373-516`、`research/reports/nurb_inspection.md:1-150`
- `forma-cfd` 资产与 V&V 核实：`crates/forma-cfd/README.md:1-180`、`crates/forma-cfd/src/lib.rs:1-131`、`crates/forma-cfd/src/mesher/tet.rs:1-200,1550-1705`、`crates/forma-cfd/src/mesher/structured.rs:1-250`、`crates/forma-cfd/src/mesher/subdivide.rs:1-90`、`crates/forma-cfd/src/mesher/quality.rs:1-180`、`crates/forma-cfd/src/volume_mesh.rs:1-180`、`crates/forma-cfd/src/solver.rs:1-220`、`crates/forma-cfd/src/gci.rs:1-140`、`crates/forma-cfd/src/mms.rs:1-150`、`crates/forma-cfd/src/sweep.rs:1-150`、`crates/forma-cfd/src/charts.rs:1-120`、`crates/forma-cfd/src/slice.rs:1-110`、`crates/forma-cfd/src/toml_lite.rs:1-140`、`crates/forma-cfd/src/patches.rs:1-150`、`crates/forma-cfd/src/bridge.rs:1-150`、`crates/forma-cfd/src/mcp.rs:1-180`、`crates/forma-cfd/tests/mesher_tests.rs:60-620`、`crates/forma-cfd/tests/vv_benchmarks.rs:790-874`
- GitHub 跟踪记录：`GoooIce/forma` PR #9、PR #24（Issues #3–#23）；`wrong-nebula/forma` 公开 Open Issues/PRs（`#87`、`#249`、`#258`、`#264`、`#271`、`#322`、`#329`、`#331`、`#338`、`#348`、`#353`、`#354`）

### 6.2 外部一手规范与开源项目
- **CalculiX (`ccx`)**：官方站 `http://www.calculix.de`、源码仓库 `https://github.com/Dhondtguido/CalculiX`（GPL-2.0-or-later；Abaqus 兼容 `.inp`、`C3D4` 剪切/体积自锁警告与 `C3D10` 推荐）
- **Elmer FEM / FEBio / Fenris**：`https://github.com/ElmerCSC/elmerfem`（GPL-2.0）、`https://github.com/febiosoftware/FEBio`（源码 MIT）、`https://github.com/InteractiveComputerGraphics/fenris`（Rust FEM 库）
- **MuJoCo MJCF 官方参考**：`https://mujoco.readthedocs.io/en/stable/XMLreference.html`（`<mesh inertia="exact">`/凸包碰撞/`<flexcomp>`）
- **ROS URDF 官方规范**：`http://wiki.ros.org/urdf/XML`、`http://wiki.ros.org/urdf/XML/link`、`http://wiki.ros.org/urdf/XML/joint`
- **OpenUSD Physics Schema 官方文档**：`https://openusd.org/release/api/usd_physics_page_front.html`、`https://openusd.org/release/api/class_usd_physics_mesh_collision_a_p_i.html`
- **机器人凸分解与转换工具**：`https://github.com/SarahWeiii/CoACD`、`https://github.com/kevinzakka/obj2mjcf`、`https://github.com/openrr/urdf-rs`；Brian Mirtich (1996), *Fast and Accurate Computation of Polyhedral Mass Properties*, J. Graphics Tools 1(2)
- **3D 打印切片器与竞品**：OrcaSlicer（`https://github.com/OrcaSlicer/OrcaSlicer`）、PrusaSlicer CLI（`https://github.com/prusa3d/PrusaSlicer`）、`https://github.com/Shpigford/nurb` 与 `https://github.com/Shpigford/nurb-benchmarks`
- **Unreal Engine 5.6 Interchange 与 OpenUSD**：`https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/InterchangeGenericMeshPipeline?application_version=5.6`、`https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/UsdStageImportOptions?application_version=5.6`
- **KiCad 9 CLI 与 IPC API**：`https://docs.kicad.org/9.0/en/cli/cli.html`、`https://dev-docs.kicad.org/`
