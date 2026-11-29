set -eu
base=/home/xubo/Code/experiments/Results/comparison-xubo-5090
native="$base/20261128-v1"
frozen="$base/20261129-libero-three-model-reuse-v1"
qmqsrc="$base/qmq-delivery/original"
frag="$1/fragment-source"
mkdir "$1/native"
cd "$1"
ln -s "$frozen/inputs" native/inputs
ln -s "$native/checkpoints" native/checkpoints
mkdir -p native/arms/groot native/arms/pi05 native/arms/cogact
printf '%s  %s\n' cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f native/inputs/requests.npz | sha256sum -c
{
  date --iso-8601=seconds
  hostname
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,compute_cap --format=csv
  sha256sum "$native/source/"pi05_native.{sh,py} "$native/code/groot/"{groot_run.sh,groot_native.py} "$native/source/"cogact.{sh,py} "$native/source/cogact-v4/"cogact.{sh,py} "$qmqsrc/run.py" "$qmqsrc/runtime.sha256" "$frag/stage.py"
} > run-provenance.txt
run_one() {
  arm=$1
  shift
  printf '\n%s %s START\n' "$(date --iso-8601=seconds)" "$arm" 
  rc=0
  "$@" || rc=$?
  printf '%s %s exit=%s\n' "$(date --iso-8601=seconds)" "$arm" "$rc" | tee -a run-status.txt
}
export CUDA_VISIBLE_DEVICES=0
export PI05_NATIVE_SOURCE="$native/source/pi05_native.py"
run_one pi05-A bash "$native/source/pi05_native.sh" "$HOME/Code" "$PWD/native" A A
run_one pi05-B bash "$native/source/pi05_native.sh" "$HOME/Code" "$PWD/native" B B denoise
run_one groot-A bash "$native/code/groot/groot_run.sh" "$PWD/native" A A
run_one groot-B bash "$native/code/groot/groot_run.sh" "$PWD/native" B B
run_one cogact-A bash "$native/source/cogact.sh" A "$PWD/native" A
run_one cogact-B bash "$native/source/cogact-v4/cogact.sh" B "$PWD/native" B
run_one qmq-fragment env QMQ_PI05_FRAGMENT_MODE=joined python3 "$qmqsrc/run.py" --campaign latency --model all --router archived --extension "$frag/stage.py" --output "$PWD/fragment"
run_one qmq-nvfp4 python3 "$qmqsrc/run.py" --campaign latency --model all --router archived --output "$PWD/nvfp4"
date --iso-8601=seconds > complete.txt
