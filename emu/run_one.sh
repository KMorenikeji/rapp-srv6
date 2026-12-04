#!/bin/sh
# usage: emu/run_one.sh S1|S3 seed method   (windows as in the paper)
case "$1$2" in
 S150000) W="86.9 212.8";; S150001) W="95.6 222.4";; S150002) W="50.5 183.6";; S150003) W="96.9 217.0";; S150004) W="79.5 190.8";;
 S352000) W="64.8 191.4";; S352001) W="45.2 185.2";; S352002) W="83.8 223.8";; S352003) W="91.3 222.2";; S352004) W="53.1 166.5";;
esac
[ "$1" = S1 ] && SC=S1_degrade_cut || SC=S3_sudden_cut
mkdir -p results/emu3
timeout 172 unshare -rnm --propagation private sh -c "mount -t tmpfs none /run; python3 emu/run_emu.py $SC $2 $3 results/emu3/$1_$2_$3.json $W" >/dev/null 2>&1
python3 -c "import json;r=json.load(open('results/emu3/$1_$2_$3.json'));print(r['scenario'],r['seed'],r['method'],round(100*r['loss_window'],2),r['bad_solves'],r['late_steps'])"
