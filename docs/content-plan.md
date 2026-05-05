# Documentation Content Plan

| Path | Tier | Description | Tags |
|---|---|---|---|
| README.md | root | Project overview, quick start, MQTT protocol summary, performance numbers | setup,onboarding,quickstart,install,mqtt |
| ARCHITECTURE.md | root | System structure, component inventory, data flows, invariants, constraints | architecture,system,components,dataflow,invariants |
| CONCEPTS.md | root | Why the design works the way it does — physics rationale, dimension weighting, chain heuristic | concepts,physics,rationale,design,algorithm,semantics |
| TODO.md | root | Sysimage build with AMDGPU — LLVM incompatibility narrative and proper-fix plan | sysimage,packagecompiler,amdgpu,llvm,roadmap |
| docs/development.md | 1 | Local setup, tests, GPU dev, profiling, env vars, troubleshooting | dev,config,env,build,commands,testing,troubleshooting |
| docs/datamodel.md | 1 | Type definitions, struct fields, JSON wire format with examples | datamodel,types,schema,json,wire-format |
| docs/api-reference.md | 1 | Reference for every exported function in the SemanticNBody module | api,reference,functions,exports |
| docs/messaging.md | 1 | MQTT topic schema, QoS, message lifecycle, retained messages, failure modes | mqtt,messaging,broker,pubsub,protocol,qos |
| docs/content-plan.md | 1 | This index | content-plan,index,navigation |
| docs/subsystems/physics/README.md | 2 | CPU diffusion loop — force/velocity/position updates, normalization, defaults | physics,diffusion,cpu,force,integration,simulation |
| docs/subsystems/gpu-backend/README.md | 2 | KernelAbstractions kernels, AMDGPU backend, memory model, fallback behavior | gpu,amdgpu,rocm,kernelabstractions,kernels,backend |
| docs/subsystems/chains/README.md | 2 | Pairwise distances, adaptive threshold, BFS extraction, NaN failure mode | chains,clustering,bfs,threshold,extraction,distance |
| docs/subsystems/worker/README.md | 2 | MQTT client, job lifecycle, error handling, one-shot Nomad pattern | worker,mqtt,job,lifecycle,app,one-shot |
| docs/subsystems/deployment/README.md | 2 | Singularity container, Nomad parameterized batch, Vault secrets, Gitea CI/CD, NFS artifacts | deployment,nomad,singularity,vault,gitea,cicd,nfs,ops |
| docs/subsystems/sysimage/README.md | 2 | PackageCompiler sysimage build, AMDGPU LLVM workaround, runtime fallback | sysimage,packagecompiler,amdgpu,llvm,startup,jit |
