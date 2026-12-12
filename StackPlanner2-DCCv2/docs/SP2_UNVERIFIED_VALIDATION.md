# SP2.0 部署验证清单

本文保留验证流程和能力边界，不包含实际部署环境或运行结果。
迁移设计参考 `docs/SP2_MIGRATION_FINAL_AUDIT_AND_DEMO_CASE.md`。

## 验证范围

验证应覆盖 SP Action Loop、三层记忆、Subagent、Artifact、HITL、SOUL、Skills 和 Run/Event。
单元测试、协议 fixtures、浏览器流程和真实外部服务验证应分别记录；不能相互代替。
长期 Memory 写入默认 dry-run 是设计边界，不代表已通过生产写入验收。

## 部署前安全检查

上线服务器前逐项确认：

- [ ] 保持鉴权开启；不要设置 `DEER_FLOW_AUTH_DISABLED=1`。
- [ ] 设置稳定且高强度的 `AUTH_JWT_SECRET`，多进程和重启期间保持不变。
- [ ] 生产环境设置 `GATEWAY_ENABLE_DOCS=false`，避免暴露 Swagger/ReDoc。
- [ ] `GATEWAY_CORS_ORIGINS` 只填写实际前端 Origin，不使用 `*`。
- [ ] 前端通过 HTTPS 访问，Gateway 只对内网或反向代理开放。
- [ ] `DEER_FLOW_INTERNAL_GATEWAY_BASE_URL` 指向内网 Gateway，不把内部地址暴露给浏览器。
- [ ] 生产启动不要使用 `--reload`；开发入口脚本只用于本地调试。
- [ ] 模型 API Key 只放在服务器环境变量或密钥服务中，不提交 Git，不写入前端。
- [ ] 任何可能泄露的模型 API Key 都应轮换。
- [ ] 反向代理限制请求体大小、连接超时和并发，日志中不要记录 Authorization、Cookie 或 API Key。

Artifact 下载需要协议校验、认证下载、路径归属校验和安全响应头；
这些代码防线不能替代服务器侧的 HTTPS、鉴权和网络隔离。

## 1. Lint 与构建

- [ ] 使用仓库声明的包管理器和锁文件安装依赖。
- [ ] 运行 Prettier、ESLint 和 TypeScript 检查。
- [ ] 运行 frontend unit tests 和 Next.js production build。
- [ ] 在适用的 Pull Request 工作流中复查 CI 结果。

实际工具版本、环境问题、测试结果和构建日志只保存在私有验证记录中。

## 2. Authenticated API 与浏览器 E2E

- [ ] 检查 `/health` 的预期成功响应。
- [ ] 在鉴权开启时验证登录和 `/api/v1/auth/me`。
- [ ] 验证 thread search、models 和 skills 的认证访问。
- [ ] 确认新对话页显示 `SP Runtime`，且 `data-assistant-id="stackplanner"`。
- [ ] 断言 `/runs/stream` 请求体使用 `assistant_id=stackplanner`。
- [ ] 检查浏览器控制台的无障碍、通知权限及状态管理警告。

仍需完成：

- [ ] 登录后完成真实 Artifact 打开和 HITL resume 全流程。
- [ ] 验证桌面端与移动端关键页面。

## 3. 真实 Subagent 与外部服务

协议 fixtures 和 fake executor 不能代替以下外部服务验证：

- [ ] Researcher 使用真实搜索服务并生成带引用的 research Artifact。
- [ ] Coder 在真实 Workspace/Sandbox 中修改文件并运行测试。
- [ ] Reporter 基于多个 Artifact 生成 report v1/v2。
- [ ] Memory recaller 从已写入的真实 DR2 Memory 召回偏好。
- [ ] Skill 白名单、用户级 custom Skill 和远程 Sandbox 组合验证。

## 4. 多模态 Perception

`supports_vision: false` 的模型只能覆盖注册、路由、上下文和 Artifact 协议，不能证明真实图片理解质量。

仍需完成：

- [ ] 配置一个 `supports_vision: true` 的模型。
- [ ] 用 PDF 页面截图、架构图和表格图片验证 perception observation。
- [ ] 检查图片正文不进入 ThreadState。

## 5. 真实长任务质量

确定性回归应覆盖 recall、委派失败、reflect、replan、artifact v1/v2、HITL 和 finish。模型质量需要另行验证：

- [ ] 至少运行 3 个 15 至 30 分钟 Case。
- [ ] 记录完成率、重复 Action、人工介入、token、耗时和 Artifact 质量。
- [ ] 验证 Summary/Condense/Prune 对质量与成本的影响。
- [ ] 将失败 Case 固化为可重复测试。

## 6. 持久化与生产恢复

- [ ] 使用目标生产数据库做跨进程 checkpoint restore。
- [ ] Gateway 重启后恢复 pending HITL，且不重复副作用。
- [ ] 多用户、多线程并发下验证 Artifact、Memory、SOUL 和 custom Skill 隔离。
- [ ] 在目标容器、反向代理、鉴权和日志环境中完成 smoke test。

## 7. 长期 Memory 写入边界

当前已实现：

- 自动只读 Memory snapshot。
- `RECALL_MEMORY` 主动召回并写入 TaskMemoryStack 摘要。
- CandidateExtractor、Judge 和 dry-run event。

当前刻意不做：

- 自动写入真实长期 Memory。
- 自动把单次成功流程升级为 Skill。

未来若启用，需要：

- [ ] 明确人工审批或策略门控。
- [ ] 通过 DR2 MemoryUpdater 写入，不新增 Memory Store。
- [ ] 验证去重、撤销、来源追踪、用户隔离和隐私策略。

## 验证记录要求

分别记录协议回归、前端检查、构建、鉴权浏览器流程和模型 smoke test 的结果。
测试组可能重叠，不能简单相加。真实端点、账号、run ID、token 数、耗时和日志应
保存在仓库外私有记录中；公开文档仅描述流程和证据边界。

## 如何确认运行的是 SP2，而不是仅替换界面

按可信度从界面到后端检查：

1. 聊天页显示 `SP Runtime`，元素的 `data-assistant-id` 为 `stackplanner`。
2. `/runs/stream` 请求体中的 `assistant_id` 为 `stackplanner`。
3. `runs` 表记录 `assistant_id=stackplanner`。
4. 同一 run 存在 `sp.action.created`、`sp.central.decided`、`sp.handler.*`、`sp.loop.*` 事件。
5. 最终 checkpoint/state 包含 `sp_task_memory`、`sp_current_stage`、`sp_last_action_id` 等 SP 字段。

CentralAgent 的动作解析应覆盖 Qwen/vLLM `reasoning_content` 中的动作 JSON；
空 `content` 不应单独作为无动作或重复调用模型的依据。
