# OpenMX-cRPA 日本語クイックスタート

[English (Quick Start)](QUICKSTART.md)

OpenMX-cRPAはOpenMX CPU版に制限乱雑位相近似（cRPA）を組み込む科学計算ソフトウェア。SrVO3、GaAs、La2CuO4の静的計算に実績がある。平面波WFN変換、RESPACK、Wannier90の外部実行を通常経路に要求しない。旧公開版では公式4.0.1からのクリーンビルドとSrVO3軽量例が成功。v0.2.0計算ソースは増分ビルドとLa2CuO4 F2通常計算に成功しているが、公開候補の新規クリーンビルドは未実施。著者独自部分のライセンスはGPL-3.0-or-later。第三者の権利条件は [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) を参照。SrVO3例は非磁性・SOCなし・非縮約PAO・周期Band・静的reciprocal direct。v0.2.0では周期磁性/SOC、孤立系、動的応答、選択出力、対象CWF選択の機能例も収録。全モードを最終F2版で再実行したわけではない。

## 一般Linux
1. OpenMX公式サイトからCPU版4.0のソース、patch 4.0.1、DFT_DATA19を入手。公式patchを独立コピーへ適用し、元sourceを変更しない。
2. MPI、C/Fortranコンパイラ、ScaLAPACK/BLACS、FFTW互換、LAPACKE/MKLを用意。実績はIntel oneAPI 2023.0.0（classic、LP64、parallel MKL）。GCC/OpenMPIや新oneAPIは未確認。詳細は [INSTALL.md](INSTALL.md)。
3. 新規build先を指定して `bash scripts/build.sh "$OPENMX_SOURCE" "$BUILD_ROOT"`。生成されるELFは `$BUILD_ROOT/native/openmx-derived/source/openmx`。既存buildと上流を上書きしない。統合処理と対称性パッチはビルドスクリプトが適用する。
4. `bash scripts/prepare_srvo3.sh "$DFT_DATA" "$RUN_DIR" light` で新規runを作成。MPI×OpenMPを割当コア数に合わせる。ohtaka以外のMPIランチャ例は `mpiexec -n 32 "$OPENMX_BIN" SrVO3_t2g.dat -nt 4`（128コアを利用できる場合）。実行前にOMP_NUM_THREADS=4、MKL_NUM_THREADSはunset、OMP_DYNAMIC=FALSE、OMP_MAX_ACTIVE_LEVELS=1、OMP_PLACES=cores、OMP_PROC_BIND=close、OMP_STACKSIZE=256Mを設定。runディレクトリから実行し、stdout/stderrをopenmx.logへ保存する。
5. 正常終了と .crpa.U 末尾の # CRPA_COMPLETE を確認。3^4軌道組×4R×1周波数では324複素要素。公式4.0.1のクリーンビルド版で全324要素の正常出力を確認済み。U/Uprime/J/Vはkind列から識別する。詳しい入力表・出力列・制約・収束確認は [USAGE.md](USAGE.md)。

## ohtaka
[専用SKILL.md](../skills/openmx-crpa-ohtaka/SKILL.md) に、環境module、MPI起動、Slurm投入例、保存方法をまとめた。buildはi8cpu計算ノード上で実行。通常計算もsrun --mpi=pmi2、-nt必須。最初の軽量計算は1ノード32MPI×4OMP、30分。80 Ry本計算例はF16cpu 8ノード256MPI×4OMP、24時間（制限時間）。現行パーティション条件と計算ポイントを確認してから投入する。共用/tmpや既存成果物を使い回さない。

## 入力・科学的注意
OpenMX .dat と crpa.in の双方でCRPA.Calc on。CRPA.Input crpa.in、CWF.Calc on。付属例はVのdxy/dxz/dyzを二つの動径殻から実係数で構成する。一般の同一原子内線形結合の構文はUSAGE.mdを参照。主meshとQgridを一致させ、Qzero.Splitは正の偶数。明示的covariantは対称性を課してよい系のみ使用し、実際に採用された操作をログで確認する。動的応答の軽量機能例も成功している。動的応答の数値精度は別途確認すること。数値条件は物質ごとに収束させること。

誘電cutoffは CRPA.Dielectric.Cutoff.Ry で指定。未指定は全基底遮蔽。縮小は静的reciprocal directのみ、正値かつCoulomb cutoff以下。物質ごとに全複素相互作用の収束を確認する。裸相互作用保持だけで遮蔽精度を判断しない。詳しくは [METHOD.md](METHOD.md)。

[拡張機能の入力例](../native/examples/README.md) と [Release Notes](../RELEASE_NOTES.md) を参照。Issue #2の条件では高G時間和10.94倍、全計算約6.68倍（旧wall timeと新OpenMX最大rank時間の比較）高速化。物理条件の収束は別途確認すること。
