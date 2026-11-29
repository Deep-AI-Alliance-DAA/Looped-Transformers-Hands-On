#!/bin/bash
cd ~/looped-test
M=~/.omlx/models/mlx-community/Inkling-2-Mini-oQ4e-mtp
ID=Inkling-2-Mini-oQ4e-mtp
KEY=$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.omlx/settings.json')))['auth']['api_key'])")
[ -f config.orig.inkling.json ] || cp $M/config.json config.orig.inkling.json
shasum -a 256 config.orig.inkling.json
rm -f result_inkling_omlx_passes.json
for p in 1 2 3 4 5; do
  echo "== passes $p"
  curl -s -m 120 -X POST -H "Authorization: Bearer $KEY" localhost:8000/v1/models/$ID/unload; echo
  sleep 5
  python3 - "$p" <<PY
import json,sys,os
src=os.path.expanduser("~/looped-test/config.orig.inkling.json")
dst=os.path.expanduser("$M/config.json")
c=json.load(open(src)); c["text_config"]["loop_config"]["num_passes"]=int(sys.argv[1])
json.dump(c,open(dst,"w"),indent=2)
PY
  grep -n '"num_passes"' $M/config.json
  python3 inkling_omlx.py --model $ID --label passes$p --out result_inkling_omlx_passes.json 2>&1
done
echo "== restore"
curl -s -m 120 -X POST -H "Authorization: Bearer $KEY" localhost:8000/v1/models/$ID/unload; echo
cp config.orig.inkling.json $M/config.json
shasum -a 256 $M/config.json
echo ALLDONE
