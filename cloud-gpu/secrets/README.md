# 一次性加密信封（one-time envelopes）

本目录存放用中继公钥加密的一次性凭据信封（`*.enc`），明文凭据永不进仓库。

- 公钥：`cloud-gpu/relay_pubkey.pem`（由 gpu-relay 在运行时发布，私钥只存在 Actions 缓存 `~/.gpu-relay/key.pem`）。
- 加密：`python cloud-gpu/scripts/encrypt_secret.py encrypt --pubkey cloud-gpu/relay_pubkey.pem --in <明文文件> --out cloud-gpu/secrets/<NAME>.enc`
- 只改本目录的推送会触发中继"准备密钥与凭据"步骤，但**不重放 GPU 队列**（gate 判定 run_queue=false）。
- 信封在队列实际派发的那次运行中被解密并删除（单次使用）；仅凭据准备、未派发队列时保留文件、仅把解密结果写入 vault 缓存。

2027-01-01：c02e1a50 的 vault 缓存因超 7 天未访问被 GitHub 回收，旧私钥随之失效；
本次提交用于触发中继重新生成密钥对并发布新公钥，随后才能封装新信封。
