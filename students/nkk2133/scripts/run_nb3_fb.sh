for seed in 0 1 2; do
  (
    acc=$(python -m ncb.run --algo nb3 --T 1000000 --seed $seed --no_iw \
          --opt sgd --loss mse --act sigmoid --nb3_feedback all 2>/dev/null | grep "classification rate")
    echo "DONE  seed $seed  ->  $acc"
  ) &
done
wait