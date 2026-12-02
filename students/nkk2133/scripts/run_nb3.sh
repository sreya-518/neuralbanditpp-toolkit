for seed in 0 1 2; do
  echo "--algo nb3 --T 1000000 --seed $seed --no_iw --opt sgd --loss mse --act sigmoid"
  echo "--algo nb3 --T 1000000 --seed $seed --no_iw --opt adam --loss ce --act leaky"
done | xargs -P 3 -I{} sh -c '
  acc=$(python -m ncb.run {} 2>/dev/null | grep "classification rate")
  echo "DONE  {}  ->  $acc"
'