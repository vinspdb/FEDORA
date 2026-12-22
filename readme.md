python -m fuzzification.fuzzify banknote -l class -o fuzzified/banknote
python -m image_encoding.tab2img banknote k5
python -m neural_network.fit_vit --dataset banknote --terms k5
python -m neural_network.eval_vit --dataset banknote --terms k5
python -m rules_extraction.make_proto --dataset banknote --terms k5


python -m fuzzification.fuzzify iris -l class -o fuzzified/iris
python -m image_encoding.tab2img iris k5
python -m neural_network.fit_vit --dataset iris --terms k5
python -m neural_network.eval_vit --dataset iris --terms k5
python -m rules_extraction.compute_ig --dataset iris --terms k5
python -m rules_extraction.make_proto --dataset iris --terms k5
python -m rules_extraction.surrogate --dataset iris --terms k5