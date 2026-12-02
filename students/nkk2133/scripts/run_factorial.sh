for seed in 0 1 2; do
  for opt in sgd adam; do for loss in mse ce; do for act in sigmoid leaky; do
    echo "--algo nb2 --T 1000000 --seed $seed --no_iw --opt $opt --loss $loss --act $act"
  done; done; done
done | xargs -P 3 -L 1 sh -c 'python -m ncb.run $0 "$@" > /dev/null 2>&1'