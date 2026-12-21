# 图片与 LivLiv 2.5D 角色

本项目使用 `web/js/live2d.js` 封装的 LivLiv Player。默认角色「大飞鱼」为 Kujira（p01），支持眨眼、待机动作、表情和音频口型。

从工作台或「角色窗口」打开「角色库」。点击头像可以预览，点击「使用此角色」后切换工作台和桌面角色。关闭预览保留原角色。切换外观不会改变对话模型、音色或人格。

安装包只附带 Kujira。打开角色库会从 GitHub 获取其他 19 个角色的头像，选中角色后按需读取模型、贴图、许可和署名。应用后，资源保存在当前用户配置的 IndexedDB 中，选择保存在同一来源的 localStorage 中。再次启动可离线使用。不同模型支持的表情和口型可能有所不同。

点击「导入 .livliv」可预览自己制作或有权使用的模型包（最大 64 MB）。使用后会在本机保存一份，不会上传到对话或生成服务。原始文件不受影响。

Kujira 与 Kujira Q 的角色作者为上善无形，女仆设计为 ZipZipPipe，模型由 LivLiv 借助 AI 制作，适用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，详见[角色来源](https://raw.githubusercontent.com/livliv-dev/player/58a5a4fc6463347009382daf9aa320645f61aba2/characters/CREDITS.md)。其他目录角色由 LivLiv 借助 AI 制作，适用 [LivLiv 精选角色许可 1.1](https://raw.githubusercontent.com/livliv-dev/player/58a5a4fc6463347009382daf9aa320645f61aba2/characters/LICENSE.md)。不可单独再分发精选角色或用来训练 AI。角色库不提供 Pen 或官方吉祥物 Nana。

LivLiv 官方提供从图片或文字描述生成角色的服务，可导出 `.livliv` 文件。项目底层的 `Character.load({ modelUrl })` 支持 `.livliv` 文件、`model.json` 目录或文件集合，因此生成后的模型可以继续接入现有播放器。角色生成是外部服务，需相应账号/API 凭证及点数；播放器本身不把任意 PNG 自动变成绑定完成的模型。

有立绘时，可以把它作为生成源；有多张设定稿时，先据此确定一张主立绘及需要保留的特征，再生成和检查角色。应检查面部、遮挡区域、转头、闭眼、口型及表情效果，再接入桌面窗口。当前未收到用户素材，未生成任何新角色。

官方参考（2026-12-17 核实）：

- [LivLiv 文档](https://livliv.ai/docs)
- [从图片生成](https://livliv.ai/docs/image)

相关代码：`web/js/live2d.js`、`desktop/src/renderer/src/components/character.tsx`。
