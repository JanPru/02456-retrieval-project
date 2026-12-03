#!/bin/bash
#BSUB -J dpr_eval
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 06:00
#BSUB -o logs/eval_%J.out
#BSUB -e logs/eval_%J.err

module load python3/3.11.9
module load cuda/12.1
source /dtu/blackhole/1e/233438/venvs/dpr/bin/activate

cd /dtu/blackhole/1e/233438/02456-retrieval-project

# Nuestro encoder, 3 poolings
for p in cls mean max; do
  python -u evaluate.py retriever=dpr model.pooling_type=$p \
    +model.query_encoder_weights_path=outputs/dpr_weights/$p/query_encoder.pt \
    +model.document_encoder_weights_path=outputs/dpr_weights/$p/document_encoder.pt
done

# Ahora el BERT con 3 poolings
for p in cls mean max; do
  python -u evaluate.py retriever=dpr +model.encoder_type=bert model.pooling_type=$p \
    +model.query_encoder_weights_path=outputs/dpr_weights/bert_$p/query_encoder.pt \
    +model.document_encoder_weights_path=outputs/dpr_weights/bert_$p/document_encoder.pt
done

# Temperatures (usando de pooling mean)
for t in 0.02 0.05 0.1; do
  python -u evaluate.py retriever=dpr model.pooling_type=mean +run_name=dpr_own_mean_T$t \
    +model.query_encoder_weights_path=outputs/dpr_weights/temperature/mean_T$t/query_encoder.pt \
    +model.document_encoder_weights_path=outputs/dpr_weights/temperature/mean_T$t/document_encoder.pt
done

# DPR sin entrenar
python -u evaluate.py retriever=dpr model.pooling_type=mean
