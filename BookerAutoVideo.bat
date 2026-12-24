@echo off
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
chcp 65001 >nul

rem ── 全局参数（主命令 -ip/-ih/-im/-ik、-sh/-sk/-sm、-ra）必须写在子命令 digiman 之前 ──
rem 注意：
rem  1) @D:\out\video2note.txt 必须真实存在（内含 LLM 等全局参数），否则整条命令无法启动
rem  2) -i2v 不是合法参数（digiman 本身就是"图生视频"，无需开关），已删除
rem  3) digiman 的前两个位置参数依次是「肖像图路径」「文案（文本或文件路径）」，
rem     原 bat 的 --text/--portrait 写法不存在，已改为位置参数
rem  4) -ra（--indextts-ref-audio）仅在 --tts-model indextts 时生效；
rem     默认 --tts-model edgetts 走逐句 TTS，不需要 -ra
python -m BookerAutoVideo @D:\out\video2note.txt ^
  -ip minimax -ih "https://metaso.cn/api/minimax/v2" -im MiniMax-H3-Image -ik "mk-DA17E394CD148EA2E5082C8EF22A17AA" ^
  -sh "https://metaso.cn/api/v3" -sk "mk-DA17E394CD148EA2E5082C8EF22A17AA" -sm MiniMax-H3 ^
  digiman "C:\Users\Administrator\Downloads\3.jpg" "口播文案：今天想跟大家聊聊一个特别实用的理财思路，很多人平时存钱都是随手往银行放一放，利息其实跑不赢通胀。今天教你一个三步法，先把钱分成三份：一份放货币基金随用随取，一份做国债或大额存单锁定收益，一份投指数基金慢慢增值。只要坚持这个分配，哪怕每个月只存一千块，几年下来也是一笔很可观的资产。记得点赞收藏，我们下期讲怎么挑选指数基金。" ^
  --out "D:\out\3-11" --micro-pose
pause
