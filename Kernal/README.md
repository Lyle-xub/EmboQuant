# QMQ 公共内核

`kernels/` 保存 5090 与 Thor 共用的 QG128 权重流、动作链、路由与投影消费者，以及 Thor 的 2SM 和打包内核。模型专用算子和调度位于相应平台的模型目录。5090 的回放将所需的公共实现放到对应运行目录，Thor 直接从本目录构建。

`bindings/` 的 CPython 扩展用 C++ 声明调用原生库。模块在模型初始化时与当次选定的库链接一次，CUDA Graph 重放直接执行捕获的节点。构建需要 C++17 编译器和当前 Python 的开发头文件，可用 `QMQ_CXX` 选择编译器。

SM120 的历史 Fragment CUBIN 按原目录表绑定。目录中的内核标识与二进制身份是复现所需的资产信息。上游 API 与许可沿用 CUTLASS、FlashRT 和 MoBiQuant 的原名称。 [许可](licenses/)

如需构建 SM120 的 Fragment 装载库，可运行 `bash Kernal/kernels/fragment/build.sh /path/to/libqmq_fragment_sm120.so`，再在 5090 资产配置中设置 `QMQ_FRAGMENT_LIBRARY`。

5090 原生 π0.5 图的捕获函数改编自 OpenPI PyTorch 模型。 [OpenPI](https://github.com/Physical-Intelligence/openpi) · [OpenPI 许可](licenses/OpenPI-LICENSE)
