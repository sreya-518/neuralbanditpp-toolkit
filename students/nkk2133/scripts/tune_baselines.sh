for seed in 0 1 2; do
  echo "--algo linucb --alpha 0.1 --seed $seed"
  echo "--algo cts --v 0.01 --seed $seed"
  echo "--algo banditron --bgamma 0.05 --seed $seed"
done | xargs -P 2 -I{} sh -c '
  acc=$(python -m ncb.run {} --T 1000000 2>/dev/null | grep "classification rate")
  echo "DONE  {}  ->  $acc"
'