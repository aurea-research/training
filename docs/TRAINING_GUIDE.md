# Aurea Versus 1 training guide

## Início rápido

1. Na raiz do projeto, compile a CLI e exporte os exemplos elegíveis:

   ```fish
   mkdir -p bin data/exports
   go build -o bin/pipeline ./cmd/pipeline
   bin/pipeline export --db data/pipeline.sqlite --strategy original --format parquet --output data/exports/exp-01
   ```

2. Publique a versão usando um remote Rclone já configurado como `gdrive` e anote o SHA-256 do manifesto:

   ```fish
   bin/pipeline upload --db data/pipeline.sqlite --source data/exports/exp-01 --remote gdrive:Lacuna/datasets --bwlimit 4M
   sha256sum data/exports/exp-01/manifest.json
   ```

3. Importe [training/colab.ipynb](../training/colab.ipynb) no Colab. Selecione uma T4 e mantenha a versão mais recente do ambiente. Execute as células 1 a 3.
4. Na célula 4, informe o SHA em `dataset_version`, escolha um `run_name` novo e use `batch_candidates = (1,)` para a primeira experiência. Execute as células 5 a 8.
5. Faça um smoke test usando um nome descartável, `max_steps = 2` e `checkpoint_steps = 1`. Rode da célula 4 até a seção 9–11.
6. Escolha outro `run_name`, configure o orçamento real e repita as células 4 a 11.
7. Execute a célula 12 para comparar o adaptador ao modelo Base na validação.
8. Execute as células 13 e 14. Baixe o GGUF de `artifacts/gguf/` no Drive.
9. Salve o GGUF como `aurea-versus-1.gguf` na pasta do Modelfile da seção 10 e execute `ollama create aurea-versus-1 -f Modelfile`.
10. Execute um dos testes HTTP da seção 10 e confira se o trecho retornado se encaixa entre o prefixo e o sufixo.

## 1. Preparar e publicar o dataset

Os comandos abaixo assumem que a coleta, a extração e, para os modos sintéticos, a destilação já gravaram dados em `data/pipeline.sqlite`. Use o caminho real do banco se for diferente. A importação do legado preserva os registros para auditoria, mas eles ficam fora da exportação de treino atual.

### Contagem e qualidade no banco

```fish
bin/pipeline validate --db data/pipeline.sqlite
sqlite3 -readonly -header -column data/pipeline.sqlite "
SELECT s.split, count(*) AS originais_tokenizados,
  count(CASE WHEN r.quality IN ('accepted_syntax','accepted_functional')
             AND r.finish='stop' THEN 1 END) AS destilados_elegiveis
FROM samples s LEFT JOIN results r ON r.id=s.id
WHERE s.tokens IS NOT NULL
  AND NOT EXISTS (
    SELECT 1 FROM origins a JOIN origins b ON a.digest=b.digest AND a.repo<>b.repo
    WHERE a.digest=s.digest
  )
  AND EXISTS (
    SELECT 1 FROM families own WHERE own.id=s.id AND own.parent=s.id
      AND NOT EXISTS (
        SELECT 1 FROM families sibling JOIN samples other ON other.id=sibling.id
        WHERE sibling.parent=own.parent AND other.split<>s.split
      )
  )
GROUP BY s.split;
SELECT quality, coalesce(finish,'desconhecido') AS encerramento, count(*) AS total
FROM results GROUP BY quality, finish ORDER BY quality, finish;
SELECT quality, count(*) AS total FROM legacy
WHERE source='dataset_nvidia_distill.jsonl' GROUP BY quality;"
```

Use a linha `train` para dimensionar o treino. A primeira consulta aplica a elegibilidade usada na exportação. A segunda conta resultados dos professores no banco inteiro, inclusive resultados fora da exportação. `rejected` e `truncated` são categorias distintas; um resultado com `finish=length` atingiu o limite de geração. `accepted_structural` indica que a resposta passou pelas verificações estruturais, mas não atingiu a exigência sintática da exportação. Na terceira consulta, um encerramento desconhecido continua desconhecido.

Em `validate`, espere `holdout_jobs: 0`. `cross_split_families` positivo indica famílias que exigem atenção e que o exportador exclui; `excluded_samples` informa o total coberto pelas regras de exclusão. Essas verificações reduzem vazamento conhecido. A cobertura de repositórios e linguagens e a revisão de exemplos reais continuam necessárias.

### Escolha da estratégia e tamanho

| `--strategy` | Completion usada em `train` |
| --- | --- |
| `original` | Trecho original de todas as linhas elegíveis. |
| `distilled` | Completion sintética somente com `accepted_syntax` ou `accepted_functional` e `finish=stop`. |
| `hybrid` | Uma completion por linha, com cotas calculadas a partir de `--distilled-percent` (30 por padrão) e da oferta aprovada. Pode diminuir o total para manter a mistura. |

Em todos os modos, validação e teste usam trechos originais. No híbrido, com `N` originais elegíveis, `D` destilações aprovadas e porcentagem `P`, o exportador calcula `S = min(D, floor(N × P / 100))` e `O = floor(S × (100 − P) / P)`. Se uma cota for zero, a exportação falha. Confira a distribuição produzida. A distribuição `source` do manifesto abrange todos os splits.

Para mudar o modo, execute uma das exportações abaixo com um diretório de destino novo:

```fish
bin/pipeline export --db data/pipeline.sqlite --format parquet --strategy original --output data/exports/original-01
bin/pipeline export --db data/pipeline.sqlite --format parquet --strategy distilled --output data/exports/distilled-01
bin/pipeline export --db data/pipeline.sqlite --format parquet --strategy hybrid --distilled-percent 30 --output data/exports/hybrid-01
```

A CLI atual não tem limite global de linhas de treino. `--shard-rows` limita linhas **por arquivo**, e o tamanho alvo padrão é cerca de 64 MiB comprimidos. Para ajustar a quantidade de exemplos **vistos** em uma execução, use `max_steps` e o batch, conforme a seção 4. O iterador pode voltar a exemplos já vistos. Isso não cria um subconjunto fixo de exatamente N linhas. `eval_rows` controla apenas o benchmark de geração do notebook.

### Integridade local e publicação

Se ainda não houver um remote, execute `rclone config`, crie `gdrive` com o backend `drive` e autorize a mesma conta que vai montar no Colab. Confirme a configuração com `rclone listremotes`. Se o remote já tiver outro nome, substitua `gdrive` nos comandos. [Configuração do Rclone para Drive](https://rclone.org/drive/#configuration)

```fish
set export_dir data/exports/original-01
jq '{strategy, format, compression, count, distribution, shards}' "$export_dir/manifest.json"
jq -e '.schema == 1 and .format == "parquet" and .compression == "zstd" and
       .distribution.split.train > 0 and .distribution.split.validation > 0 and
       .count == ([.shards[].rows] | add)' "$export_dir/manifest.json"
jq -r '.shards[] | "\(.sha256)  \(.name)"' "$export_dir/manifest.json" | begin
    cd "$export_dir"
    sha256sum -c -
end
bin/pipeline upload --db data/pipeline.sqlite --source "$export_dir" --remote gdrive:Lacuna/datasets --bwlimit 4M
set version (sha256sum "$export_dir/manifest.json" | cut -d ' ' -f 1)
bin/pipeline upload --db data/pipeline.sqlite --status | jq --arg version "$version" 'select(.dataset == $version)'
jq '.shards | length + 1' "$export_dir/manifest.json"
```

No status, para esse destino e essa versão, espere `state: "verified"` e `objects` igual ao número de shards mais um manifesto. Se houver `retry_wait`, corrija a causa e repita o mesmo upload. Para uma conferência independente no remote, compare o hash do manifesto remoto e use a célula 5 para ler e verificar **todos** os shards do Drive:

```fish
rclone cat "gdrive:Lacuna/datasets/$version/manifest.json" | sha256sum
echo "$version"
```

O manifesto fica em `Lacuna/datasets/<sha-do-manifesto>/manifest.json`, e os arquivos referenciados ficam em `Lacuna/datasets/objects/<sha-do-shard>.parquet`. O upload verifica SHA-256 local e MD5 remoto; a célula 5 verifica SHA-256 a partir do Drive. O fluxo foi exercitado com o backend local do Rclone, e o remote Google Drive ainda precisa de validação real. [Documentação do Rclone para Drive](https://rclone.org/drive/)

## 2. Configurar o Google Colab

1. Abra o Colab e use **Arquivo → Fazer upload do notebook** para abrir `training/colab.ipynb`.
2. Em **Ambiente de execução → Alterar tipo de ambiente de execução**, escolha **T4 GPU**. Mantenha **Mais recente (recomendado)**. A célula 2 prepara o Python 3.12 do treino separadamente do Python do Colab. [Versões do ambiente Colab](https://research.google.com/colaboratory/runtime-version-faq.html)
3. **Célula 1, Hardware e CUDA.** Execute e confira `gpu`, `driver` e `reported_memory_mib`. O notebook exige exatamente uma GPU identificada como T4 e pelo menos 14.500 MiB reportados. A memória utilizável pode ficar abaixo dos 16 GB nominais.
4. **Cell 2. Pinned dependencies.** Use a complete checkout with `training/requirements-colab.lock`. The notebook checks the working directory, its parent, and the standard checkouts in `/content`. It clones Aurea Training by default. Set `AUREA_SOURCE_REF` to choose a published branch or tag. Setting `LACUNA_SOURCE_REF` alone still selects a revision of the original repository. The Python 3.12 environment and Drive paths retain their existing names.
5. **Célula 3, Google Drive.** Autorize a montagem. O notebook usa `/content/drive/MyDrive`. A pasta Rclone precisa estar visível nesse mesmo Drive.
6. **Célula 4, Configuração.** Ajuste os campos da tabela abaixo e execute a célula.
7. **Células 5 a 8.** Execute, em ordem, integridade do dataset, máscara FIM, montagem dos argumentos de QLoRA e sondagem de VRAM. O modelo é carregado pela sondagem e novamente pelo treino em processos separados.
8. **Seção 9–11.** Execute para treinar ou retomar. Depois, execute **12** para avaliação, **13** para exportação e **14** para o relatório.

| Campo da célula 4 | Valor atual e uso |
| --- | --- |
| `published_datasets` | `Lacuna/datasets`, relativo a MyDrive. Ajuste ao destino Rclone. |
| `dataset_version` | Vazio por padrão. Informe o SHA de 64 caracteres para fixar a versão. Se vazio, usa a versão já fixada na execução ou, para uma nova execução, o manifesto mais recente por data de modificação. |
| `training_runs`, `run_name` | `Lacuna/training` e `qwen-fim`. Formam a pasta da execução em MyDrive. Use um nome simples e distinto para cada experimento. |
| `revision` | `REVISION` do projeto. Deve coincidir com `tokenizer_revision` do dataset. |
| `max_steps`, `checkpoint_steps` | 500 e 50. Controle do orçamento e do intervalo de checkpoint/avaliação por loss. |
| `batch_candidates`, `memory_headroom_mib` | `(1, 2, 4)` e 1024. A sondagem escolhe o maior batch aprovado. Use `(1,)` para começar de forma conservadora. |
| `shuffle_buffer` | 512 linhas. Um buffer maior mistura melhor linhas próximas e usa mais RAM do host. |
| `eval_rows`, `eval_tokens` | 50 exemplos e 128 tokens por geração na célula 12. Fixe-os entre comparações. O limite de linhas não se aplica ao cálculo de `eval_loss` do Trainer. |

## 3. Hiperparâmetros

A recomendação inicial é manter os valores implementados e testar alterações isoladamente depois de obter uma referência. Campos fixos exigiriam uma mudança no script em outra tarefa. Os parâmetros herdados abaixo correspondem ao Transformers **4.51.3** fixado no lock. [TrainingArguments 4.51.3](https://huggingface.co/docs/transformers/v4.51.3/main_classes/trainer)

| Parâmetro | Padrão e ajuste inicial na T4 | Qualidade, velocidade, VRAM e momento de alterar |
| --- | --- | --- |
| Modelo base | `Qwen/Qwen2.5-Coder-1.5B` em 4 bits. ID fixo, revisão configurável. | Preserva a base da comparação FIM. Uma arquitetura maior tende a exigir mais memória e tempo. Só troque em experimento separado, com revisão e dataset compatíveis. |
| LoRA rank | 16, fixo. Mantenha 16. | Define capacidade do adaptador. Rank maior aumenta parâmetros, estado e cálculo; pode aprender mais ou memorizar. Investigue só após evidência de capacidade insuficiente em validação. |
| LoRA alpha | 16, fixo. Mantenha 16. | Controla a escala da adaptação em relação ao rank. Pode mudar a estabilidade e a retenção de capacidades com impacto direto pequeno em tempo/VRAM. Ajuste junto da análise do rank e do LR. |
| LoRA dropout | 0, fixo. Mantenha 0. | Regulariza a contribuição do adaptador. Pode reduzir memorização, com possível custo de cálculo e compatibilidade de kernels. Considere depois de confirmar overfitting. |
| Learning rate | `2e-4`, fixo. Use como ponto de partida. | Controla o tamanho das atualizações. LR excessivo pode produzir oscilações ou degradar a base; LR baixo pode exigir mais passos. Quase não altera VRAM por passo. |
| Batch size | CLI 1; notebook sonda 1, 2 e 4. Comece em 1. | Mais exemplos por microbatch podem amortizar custo e suavizar gradientes, com mais VRAM e mudança de cobertura por passo. Aumente só com margem medida e um smoke test novo. |
| Gradient accumulation | 4, fixo. Mantenha 4. | Quatro microbatches por atualização. Aumenta o batch efetivo e o tempo por update; costuma ser mais barato em VRAM do que aumentar o microbatch. Altere se precisar mudar o batch efetivo. |
| Context length | 2.048, fixo. Mantenha. | Contexto maior pode ajudar dependências distantes e aumenta tempo/VRAM. Uma janela diferente exige preparar e validar o dataset de novo. |
| Epochs | Default herdado 3; `max_steps` positivo governa o treino. | Mais passagens aumentam exposição e risco de sobreajuste. O custo total cresce; a memória por passo tende a ficar semelhante. Controle pela cobertura aproximada de `max_steps`. |
| Max steps | Obrigatório na CLI, 500 no notebook. Use o perfil e a margem de tempo medidos. | Mais atualizações podem melhorar ou degradar a generalização. Aumentam duração e número de checkpoints, sem elevar diretamente o pico de um passo. Trocar o orçamento requer outra execução. |
| Warmup | 0 passos e razão 0, herdados. Mantenha na primeira referência. | Uma rampa pode suavizar o começo, consumindo parte do orçamento em LR baixo. Efeito pequeno em VRAM e custo por passo. Investigue se há instabilidade inicial recorrente. |
| Weight decay | 0, herdado. Mantenha. | Regularização dos pesos atualizados. Pode ajudar com overfitting ou enfraquecer adaptação, com impacto pequeno no passo e na VRAM. |
| Otimizador | `adamw_8bit`, fixo. Mantenha. | Estado em 8 bits limita memória de otimizador. Trocar muda estado, convergência e desempenho; requer teste e um novo treino. |
| Scheduler | Linear, herdado. Mantenha. | Reduz o LR ao longo de `max_steps`. Trocar muda o perfil de convergência e tem impacto pequeno direto em velocidade/VRAM. |
| Precisão | FP16, BF16 desligado, base em 4 bits. Mantenha na T4. | Reduz VRAM e pode acelerar kernels. FP16 pode apresentar overflow; investigue dados, gradientes e versões antes de alterar precisão. |
| Gradient checkpointing | Ativo, com Unsloth. Mantenha. | Recalcula ativações para reduzir pico de VRAM, aumentando o cálculo por passo. Só avalie desligar se houver margem medida. |
| Packing | Desligado. Mantenha. | Com packing, pode haver menos padding e mais tokens úteis por lote. A revisão atual não oferece esse caminho e seria preciso preservar fronteiras e máscaras. |
| Seed | 42, fixa. Mantenha para comparação. | Controla inicialização e embaralhamento. Múltiplas seeds medem variação, sem efeito sistemático de velocidade ou VRAM. |
| Checkpoint e avaliação | 50 atualizações, ajustável com `checkpoint_steps`/`--save-steps`. | Um intervalo menor reduz o trabalho perdido e aumenta a frequência de validação, I/O e uso do Drive. Avaliação usa batch 1. |
| Clipping e logs | Norma máxima 1,0 herdada; logs a cada 10 passos. | Clipping limita atualizações extremas. Picos recorrentes ainda exigem diagnóstico. Logs mais frequentes aumentariam I/O e não corrigem instabilidade. |

## 4. Perfis iniciais por escala

Os tamanhos da tabela são de **`train`**, sem validação e teste. São orçamentos exploratórios para batch 1 e acumulação 4, sem pressupor que o Colab terá tempo para completar a tabela. O teto teórico indicado é o de **tokens de entrada processados**, incluindo padding (`passos × 4 × 2.048`), e não representa tokens supervisionados nem tokens efetivamente medidos. Alvos supervisionados variam com o tamanho das completions e incluem EOS quando válido. Em batch 2 ou 4, os tetos e apresentações por passo multiplicam por 2 ou 4. O Trainer pode ter microbatches parciais na fronteira de uma passagem.

| Exemplos | Estratégia e passos iniciais | Apresentações aprox. / teto de tokens | Avaliar e salvar a cada | Retomada, overfitting e viabilidade |
| ---: | --- | ---: | ---: | --- |
| 1.500 | Original; 300 passos | 1.200 / 2.457.600 | 25 passos | Retome da mesma pasta. Maior risco se repetir o conjunto ou houver clones. Piloto curto para medir a sessão. |
| 5.000 | Original; 750 passos | 3.000 / 6.144.000 | 50 passos | Retome do último compatível. Observe diferenças entre linguagens e sinais de sobreajuste. |
| 15.000 | Original e comparação híbrida separada; 1.500 passos | 6.000 / 12.288.000 | 100 passos | Retome com o SHA fixo por execução. Compare com holdout comum; pode exigir mais de uma sessão. |
| 50.000 | Original ou híbrido auditado; 2.500 passos | 10.000 / 20.480.000 | 125 passos | Preserve checkpoints no Drive. A cobertura será parcial; examine a distribuição vista e o custo da validação. |
| 100.000 | Piloto com orçamento igual entre estratégias; 4.000 passos | 16.000 / 32.768.000 | 200 passos | Programe sessões retomáveis. Cobertura baixa; redundância local ainda pode causar memorização. |
| 250.000 | Piloto parcial com manifesto fixo; 6.000 passos | 24.000 / 49.152.000 | 250 passos | Retome entre sessões. Confirme espaço no Drive e quanto da distribuição de fato foi vista. |
| 500.000 | Piloto parcial; 8.000 passos | 32.000 / 65.536.000 | 400 passos | Trate validação e I/O como custos medidos. A escala do dataset reduz a cobertura do piloto, sem eliminar o risco por famílias. |
| 1.000.000 | Piloto parcial; 10.000 passos | 40.000 / 81.920.000 | 500 passos | Use retomada persistente. A viabilidade de uma passagem completa no Colab permanece desconhecida. |

A opção `distilled` é uma ablação útil quando há sintéticos aprovados em quantidade suficiente, com o mesmo holdout e orçamento comparável. Em qualquer escala, a avaliação periódica percorre a validação disponível. Se ela dominar a duração, escolha um intervalo maior **antes** de abrir a execução real. Uma comparação de original e híbrido com o mesmo número de passos pode supervisionar quantidades diferentes de tokens.

Estime o custo depois dos primeiros passos estáveis. Use dois registros `optimizer_step` do mesmo segmento para calcular `(passo₂ − passo₁) / (tempo₂ − tempo₁)`. Divida os passos restantes por essa vazão. Se o intervalo não incluiu avaliação e gravação, some o custo observado desses eventos vezes quantos faltam. Exclua carga inicial e use um intervalo suficientemente longo para amortizar ruído. Recalcule após retomar ou se o Drive desacelerar. Nenhuma das escalas acima tem duração ou pico de VRAM medido em treino real na T4 neste projeto.

## 5. Validação e smoke test

- **Manifesto e checksums.** Rode o preflight local da seção 1 e a célula 5. Espere um dicionário como `{'train': 1500, 'validation': 100, 'test': 100}` apenas como exemplo de formato. A versão escolhida deve ser o SHA do manifesto. `Shard checksum mismatch`, arquivos ausentes ou validação vazia impedem prosseguir.
- **Splits.** Confira `train` e `validation` positivos e reserve `test` para avaliação final. O notebook exige validação. O split acompanha grupos de repositórios; poucas origens podem deixar um split vazio.
- **FIM e EOS.** A célula 6 confere os três marcadores como tokens unitários, o EOS nativo e as labels `-100` no contexto. O padding também recebe `-100` no collator. Espere `context_labels_masked` e `completion_labels` positivos, `sequence_tokens ≤ 2048` e `native_eos_supervised` verdadeiro nos registros da exportação atual. A etapa decodifica o alvo sem imprimir o código. Falhas de fronteira FIM, round trip, revisão ou tamanho indicam dataset/tokenizer incompatível.
- **Sondagem.** A célula 8 mede uma atualização sintética com quatro microbatches de 2.048 tokens. Leia `cuda_peak_allocated_bytes`, `cuda_peak_reserved_bytes`, `cuda_free_bytes` e `status`. Comece com batch 1. A sondagem isolada não mede o custo de avaliação, I/O, nem garante estabilidade de toda a execução.
- **Smoke test do treino.** Em um `run_name` novo, configure dois passos, checkpoint a cada passo e batch 1. Execute da célula 4 até 9–11. Espere `checkpoint-1/`, pelo menos um `eval_loss` finito, `adapter/adapter_model.safetensors` e `completed.json`. Falha antes dos marcadores exige investigar o erro. Para a execução principal, mude o nome da pasta e refaça as células.
- **Baseline.** A célula 12 avalia o Base e o adaptador no mesmo subset. Se quiser o Base antes de treinar, execute esta célula adicional após a célula 5:

```python
baseline_args = ["--dataset", dataset, "--verified-manifest", manifest_sha,
                 "--engine", "transformers", "--split", "validation",
                 "--revision", settings.revision, "--limit", settings.eval_rows,
                 "--max-tokens", settings.eval_tokens]
baseline = call(repo, "evaluate.py", baseline_args, capture=True)
atomic_json(run / "baseline.json", baseline)
```

## 6. Treinar e acompanhar

Execute a seção **9–11** depois de aprovar o smoke test e configurar uma pasta para a execução principal. O Trainer exibe progresso no notebook e grava o histórico em `telemetry.jsonl` no Drive. A avaliação por loss ocorre a cada `checkpoint_steps`. A célula 12 mede qualidade de geração separadamente.

| Métrica | Onde encontrar e interpretar |
| --- | --- |
| Training loss | `metrics.loss` em eventos `trainer_log` e na saída do Trainer nos intervalos de log. Compare tendências em passos equivalentes. |
| Evaluation loss | `metrics.eval_loss` na validação. Queda de treino com subida persistente em validação sugere overfitting; ambas estagnadas podem indicar subajuste, dados difíceis ou orçamento insuficiente. |
| LR e gradient norm | `metrics.learning_rate` e `metrics.grad_norm` quando emitidos pelo Trainer. Oscilações, picos recorrentes ou valores não finitos pedem investigação. Uma norma registrada alta pode ser a medida anterior ao clipping. |
| Utilização de GPU | Consulta externa com `nvidia-smi`; não entra no JSONL do projeto. Utilização baixa com carregamentos longos pode indicar I/O ou tokenização no host. |
| VRAM | `cuda_allocated_bytes` são tensores ativos; `cuda_reserved_bytes` inclui reserva do alocador; `cuda_peak_bytes` registra o pico alocado no processo atual. O pico reservado aparece na sondagem e em `completed.json`. |
| Steps/s e ETA | Barra de progresso, métricas finais quando emitidas e o cálculo por `optimizer_step` da seção 4. Na retomada, o relógio do callback reinicia. |
| Tokens/s | O treino atual não registra contagem real de tokens por passo. Para uma estimativa, multiplique steps/s pelo batch efetivo e pelo tamanho médio tokenizado medido; informe se conta entrada ou alvos. A avaliação registra `tokens_per_engine_second` para geração. |
| Tempo e progresso | `elapsed_seconds` e `step` no JSONL, com `max_steps` como denominador. Tempo total na retomada precisa agregar segmentos. |
| Checkpoints | Evento `checkpoint_saved`, diretórios `checkpoint-N` e marcador `lacuna-checkpoint.json`. Aguarde o marcador antes de assumir persistência. |

Se houver um terminal concorrente ligado à mesma VM, observe a GPU sem alterar o treino:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv -l 5
```

Continue enquanto a execução estiver estável, a validação não apresentar deterioração persistente e as completions mantiverem encaixe contextual. Interrompa diante de NaN, erros de dados, OOM repetido ou regressão sustentada em completions do holdout. Se a loss cair e o modelo passar a repetir contexto, gerar prosa ou terminar antes do ponto correto, avalie checkpoints anteriores. Perdas maiores entre datasets podem refletir alvos mais difíceis ou mudança de distribuição. Compare ao Base e a checkpoints da mesma configuração antes de decidir. Nenhum valor absoluto de loss prova qualidade.

## 7. Interromper e retomar

1. Aguarde um evento `checkpoint_saved` e confira o marcador no Drive. Interrompa a célula em execução pelo Colab. O script não oferece salvamento manual sob demanda nem garante checkpoint ao receber uma interrupção. Tudo após o último checkpoint completo pode precisar ser refeito.
2. Após desconexão, verifique se a sessão ainda está executando. Evite abrir um segundo treino escrevendo na mesma pasta. Se a VM expirou, reconecte à T4, reinstale o lock, monte o mesmo Drive e refaça as células com o mesmo `run_name`, manifesto, revisão, batch, passos máximos, intervalo e buffer.
3. A seção 9–11 usa `--auto-resume`. Ela seleciona o maior `checkpoint-N` com marcador compatível e arquivos esperados: `trainer_state.json`, `optimizer.pt`, `scheduler.pt`, `rng_state.pth` e `adapter_model.safetensors`. Preserve a pasta inteira, inclusive configuração do adaptador e estado adicional de precisão quando presente. `training-config.json`, `dataset-manifest.json`, `dataset-version.json` e `vram-probe.json` dão contexto à retomada. A presença dos arquivos não certifica que o conteúdo esteja íntegro.
4. Se o mais recente estiver corrompido, mantenha-o para diagnóstico, confira um anterior dentro da pasta original e use retomada explícita em uma célula adicional, depois da sondagem. Troque `checkpoint-50` por um que exista:

```python
call(repo, "train.py", [*common, "--batch-size", batch_size,
                        "--resume", run / "checkpoint-50"])
adapter = run / "adapter"
```

A retomada restaura o estado do Trainer, mas o iterador é reconstruído e os lotes iniciais são pulados. Não há cursor persistente do stream nem garantia de equivalência bit a bit. O parâmetro `max_steps` faz parte da compatibilidade. Uma execução concluída com adaptador e `completed.json` é reconhecida pelo modo automático.

**Dataset novo** exige um novo `run_name` e uma versão de manifesto própria. O fluxo atual inicia a partir do Base e não oferece `--adapter` no treino para inicializar uma nova etapa pelo LoRA existente. Reutilize o adaptador para avaliação, inferência e exportação. Para estudar adaptação cumulativa seria necessário um fluxo próprio com pesos iniciais do adaptador e novo estado de optimizer/scheduler, distinto da retomada. Na CLI atual, use o Base para comparar estratégias ou versões. Monitore esquecimento catastrófico mantendo holdouts fixos de linguagem, framework e estilo de completion; use dados originais representativos e selecione o checkpoint pelo comportamento em tarefas antigas e novas.

## 8. Avaliar qualidade e selecionar checkpoint

Faça três execuções independentes, uma por estratégia, e use o mesmo conjunto de avaliação com ground truth original. Para cada adaptador, use o mesmo motor, revisão, limite, ordem de amostras e orçamento de geração. A quantidade de tokens supervisionados não é medida automaticamente; informe essa limitação ao comparar ganhos. A célula 12 grava `evaluation.json`; ela usa o adaptador final e o Base em Transformers/Unsloth. Para comparar outros adaptadores num único conjunto, escolha um `dataset` de avaliação fixo na célula 5 e execute:

```python
args = ["--dataset", dataset, "--verified-manifest", manifest_sha,
        "--engine", "transformers", "--split", "validation",
        "--revision", settings.revision, "--limit", settings.eval_rows,
        "--max-tokens", settings.eval_tokens]
runs = drive_root / settings.training_runs
variants = {
    "base": None,
    "original": runs / "original-01" / "adapter",
    "distilled": runs / "distilled-01" / "adapter",
    "hybrid": runs / "hybrid-01" / "adapter",
}
results = {}
for name, path in variants.items():
    if path is not None and not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(path)
    results[name] = call(repo, "evaluate.py",
                         args if path is None else [*args, "--adapter", path], capture=True)
assert len({value["sample_ids_sha256"] for value in results.values()}) == 1
atomic_json(run / "evaluation-comparison.json", results)
```

Substitua os nomes de exemplo pelos seus diretórios reais. Você também pode apontar `--adapter` para um checkpoint com o adaptador completo. Só use `--split test` depois de congelar a seleção. Compare também o SHA do manifesto, a revisão, `count` e `max_tokens`.

| Medida | Interpretação |
| --- | --- |
| Exact match | Igualdade textual com ground truth, incluindo formatação. Útil para completions deterministicamente esperadas; alternativas válidas podem falhar. |
| Edit similarity | Similaridade textual do `SequenceMatcher` entre 0 e 1. Ajuda a distinguir pequenas diferenças de regeneração ampla. |
| Token accuracy | Tokens iguais na mesma posição, sobre o maior dos dois comprimentos; deslocamentos podem penalizar a sequência inteira. |
| Consistência contextual | `structural_compatible`, `duplicates_context` e `explanation` são heurísticas. Inspecione se o trecho encaixa sem repetir delimitadores ou linhas já fornecidas. |
| Validade sintática | `syntax_validity` sai como `null`. O benchmark neural não recompõe e compila o código. Valide manualmente trechos recompostos num ambiente autorizado. |
| Correção funcional e Pass@1 | `functional_pass_rate` sai como `null`. Pass@1 exige um teste funcional da primeira geração de cada tarefa. Execute testes controlados à parte e registre passagens sobre o total avaliado. |
| Encerramento | `natural_end` verifica término observado antes do limite. Uma resposta curta, incompleta ou vazia ainda pode terminar com stop; examine junto da estrutura. |
| Latência e tokens/s | `latency_seconds` mede a chamada/generação e `mean_first_seconds` distingue primeiro fragmento do Ollama e primeiro token em Transformers. A vazão se baseia no tempo de engine de cada backend. Compare dentro do mesmo backend e configuração. |

O Trainer seleciona o melhor checkpoint pela `eval_loss` quando existe validação. Para escolher o artefato final, compare também completions dos checkpoints com menor loss e com diferentes estágios do treino. Dê preferência ao que melhora em tarefas de holdout, reduz repetições e explicações sem aumentar saídas truncadas, e atende ao orçamento de latência medido. Defina os critérios antes de consultar o split de teste. Melhorar apenas em treino ou em arquivos quase idênticos é compatível com memorização. Inspecione famílias e proveniência, separe repositórios e compare por linguagem. O pré-treinamento pode já ter incluído código público escolhido para o holdout.

## 9. Exportar, conferir e baixar o modelo

A seção 9–11 grava o adaptador escolhido em `<run>/adapter/`. A célula 13 publica `<run>/artifacts/adapter/` e `<run>/artifacts/gguf/` e reaproveita a pasta se ela já existir. Para incluir o modelo mesclado em 16 bits, execute no Colab com uma pasta de saída inédita:

```python
call(repo, "export.py", ["--adapter", run / "adapter",
                         "--output", run / "artifacts-merged",
                         "--revision", settings.revision, "--merged"])
```

Essa chamada também exporta o adaptador e o GGUF. O exportador exige um único GGUF, confere Q4_K_M, IDs e conteúdo dos marcadores FIM e EOS contra a revisão oficial. A validação dos metadados não mede qualidade. Confira arquivos e gere um SHA da sua exportação:

```python
import hashlib

gguf, = (run / "artifacts" / "gguf").glob("*.gguf")
with gguf.open("rb") as source:
    print(gguf.name, gguf.stat().st_size, hashlib.file_digest(source, "sha256").hexdigest())
```

No Drive, abra `Lacuna/training/<run_name>/artifacts/gguf/` e baixe o arquivo. Compare `sha256sum aurea-versus-1.gguf` com o hash exibido no Colab, mesmo que tenha renomeado o arquivo. Mantenha a configuração e os pesos juntos se baixar o adaptador ou modelo mesclado.

Para avaliar regressão após quantização, use as mesmas entradas do holdout e o mesmo limite de geração no adaptador antes da exportação e no GGUF importado. Compare estabilidade estrutural, encerramento, similaridade e checagem manual/funcional das mesmas completions. A mudança de backend e hardware pode contribuir para as diferenças; isole o efeito da quantização somente com uma comparação controlada no mesmo backend. O notebook deixa `gguf_inference_comparison` como `null`.

## 10. Usar localmente no Ollama

No Ryzen 5 5625U com 16 GB em single-channel e Vega 7 integrada, comece em CPU com seis threads, contexto de 2.048 tokens, geração gulosa e saída de 128 tokens. Teste 12 threads e janelas maiores somente medindo latência e RAM no mesmo conjunto. O Base instalado anteriormente foi exercitado em CPU. O uso da GPU integrada depende do backend disponível e do reconhecimento do dispositivo. Confirme o modo efetivo com `ollama ps`.

Na pasta com `aurea-versus-1.gguf`, salve o seguinte Modelfile. O template é a identidade do prompt, e a API com `raw: true` permite enviar os marcadores nativos diretamente, sem chat.

```text
FROM ./aurea-versus-1.gguf
TEMPLATE """{{ .Prompt }}"""
PARAMETER num_ctx 2048
PARAMETER num_predict 128
PARAMETER temperature 0
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.0
PARAMETER stop "<|endoftext|>"
PARAMETER stop "<|fim_prefix|>"
PARAMETER stop "<|fim_suffix|>"
PARAMETER stop "<|fim_middle|>"
PARAMETER stop "<|fim_pad|>"
PARAMETER stop "<|file_sep|>"
PARAMETER stop "<|repo_name|>"
```

```fish
ollama create aurea-versus-1 -f Modelfile
ollama show aurea-versus-1
```

Se a API local ainda não estiver em execução, abra `ollama serve` em outro terminal. `num_thread` e `num_gpu` vão no objeto `options` da API; `num_gpu:0` força CPU nos exemplos. Com temperatura zero, top-p e top-k são conservados como parâmetros de partida para uma eventual geração amostrada. Em experimentos amostrados, teste temperatura baixa e mantenha seed e limites fixos. Penalidade 1,0 preserva a possibilidade de repetir identificadores legítimos. Os stops encerram em EOS ou marcadores de controle. Um limite maior de saída permite funções longas e aumenta latência potencial.

| Máximo de saída | Contexto inicial | Uso |
| ---: | ---: | --- |
| 128 | 2.048 | Padrão para expressões, linhas e blocos curtos. |
| 256 | 2.048 | Blocos intermediários; corte o contexto de entrada para deixar espaço. |
| 512 | 2.048; experimente 4.096 apenas se a entrada exigir | Funções maiores. Compare o custo e o encaixe antes de adotar. |

Inclua marcadores, prefixo, sufixo e orçamento de saída na janela. Os exemplos abaixo são curtos. Execute no Fish:

```fish
jq -n --arg p '<|fim_prefix|>def clamp(value, lower, upper):
    <|fim_suffix|>

assert clamp(12, 0, 10) == 10
<|fim_middle|>'   '{model:"aurea-versus-1",raw:true,stream:false,prompt:$p,options:{num_ctx:2048,num_predict:128,num_thread:6,num_gpu:0,temperature:0,seed:42}}'   | curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:11434/api/generate   | jq '{response,done_reason,prompt_eval_count,eval_count,tokens_per_second:(if .eval_duration > 0 then .eval_count * 1000000000 / .eval_duration else null end)}'
```

```fish
jq -n --arg p '<|fim_prefix|>function formatPrice(cents: number): string {
  <|fim_suffix|>
}
console.log(formatPrice(1250));
<|fim_middle|>'   '{model:"aurea-versus-1",raw:true,stream:false,prompt:$p,options:{num_ctx:2048,num_predict:256,num_thread:6,num_gpu:0,temperature:0,seed:42}}'   | curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:11434/api/generate   | jq '{response,done_reason,eval_count}'
```

Espere apenas o trecho ausente, que pode incluir espaços ou quebras de linha. Reconstitua prefixo + resposta + sufixo antes de julgar indentação e completude. `done_reason=length` indica limite atingido. Para benchmark no mesmo holdout legado e com o mesmo orçamento:

```fish
uv venv --python 3.12 data/tokenizer
uv pip install --python data/tokenizer/bin/python 'transformers==4.51.3' 'tokenizers==0.21.4'
data/tokenizer/bin/python training/evaluate.py --engine ollama --legacy-holdout eval_holdout.jsonl --model qwen2.5-coder:1.5b-base --limit 5 --max-tokens 128
data/tokenizer/bin/python training/evaluate.py --engine ollama --legacy-holdout eval_holdout.jsonl --model aurea-versus-1 --limit 5 --max-tokens 128
```

Para Parquet local, instale também `pyarrow==19.0.1` nesse ambiente e troque `--legacy-holdout eval_holdout.jsonl` por `--dataset data/exports/original-01 --split validation`. O benchmark Ollama configura janela de `2048 + max_tokens` e geração determinística. Para um comparativo de threads, use a API HTTP com opções explícitas, pois o script de avaliação não possui flag de threads. [Modelfile](https://docs.ollama.com/modelfile) · [API de geração](https://docs.ollama.com/api/generate)

## 11. Troubleshooting

| Sintoma | Ação |
| --- | --- |
| CUDA out of memory | Reinicie a VM se sobrou processo ocupando a GPU. Para execução nova, use `batch_candidates = (1,)`, refaça a sondagem e rode o smoke test. OOM no batch 1 é bloqueio para essa configuração. Alterar batch invalida retomada da execução antiga. |
| Dependências incompatíveis ou Unsloth falha ao importar | Confirme T4 e um checkout da mesma revisão do notebook. A célula 2 prepara o Python 3.12 de treino. Em runtime limpo, rerode a célula 2. Use o primeiro erro de CUDA/ABI ou resolução para diagnosticar; mantenha o lock e a ordem de importação. |
| Tokenização, EOS ou máscara falhou | Confira a revisão do tokenizer e o SHA do manifesto, rode novamente as células 5 e 6. Reprepare/exporte a versão compatível. Não edite shards publicados nem remova marcadores. |
| Loss NaN ou gradientes instáveis | Pare após assegurar um checkpoint saudável quando possível. Confira se a contaminação veio de uma nova versão do dataset, se há alvos válidos e se a sondagem e o smoke passaram. Repita em sessão limpa com batch 1. Mudar LR ou warmup pede uma alteração futura do script e um novo experimento. |
| Loss alta ou estacionária | Compare com o Base e checkpoints anteriores em exemplos idênticos. Inspecione labels, alvos truncados, tamanho e diversidade e o tipo de completion; evite ampliar passos sem entender o erro. |
| Checkpoint corrompido | Confirme pasta, manifesto e configuração. Use um checkpoint anterior completo com `--resume`. O marcador de presença não detecta corrupção interna. |
| Drive não monta | Confirme a conta e a autorização da célula 3. Reconecte e remonte antes de gravar. Se a pasta de saída não estiver no Drive montado, não prossiga. |
| Dataset incompleto | Confira SHA, status do uploader e disponibilidade de cada objeto. Repita o upload do mesmo diretório e valide novamente na célula 5. |
| Colab desconectou | Confirme se o processo ainda está rodando. Se expirou, use o procedimento da seção 7 com a mesma configuração e sem escritores concorrentes. |
| Exportação GGUF falhou | Verifique a primeira falha do Unsloth, espaço e disponibilidade do Drive e integridade de `adapter_config.json` e dos pesos. Use pasta nova em uma tentativa manual. Se `artifacts/` já existir, a célula 13 pula a exportação. |
| Modelo produz explicações | Envie o FIM cru, sem instruções em formato de chat. Compare com o Base, inspecione a origem dos alvos e teste o modo original para detectar problema nos sintéticos. |
| Repete prefixo ou sufixo | Confira ordem dos marcadores, corte de contexto e stops. Compare Base e adaptador com temperatura zero e penalidade 1,0; teste diferenças de contexto antes de penalizar tokens legítimos. |
| Completion termina cedo | Inspecione `done_reason`, a janela restante e os stops. Se atingir o limite, experimente 256 ou 512. Se parar cedo com stop, compare o trecho ao Base e procure EOS/encerramentos ruins nos exemplos usados no treino. |
| Regressão no GGUF | Confirme o hash, Q4_K_M, Base/revisão e comportamento FIM. Reavalie entradas e limites idênticos e registre diferenças de backend. Preserve o adaptador/mesclado para reproduzir a exportação. |

## Evidência disponível

A estrutura do notebook, o tokenizer oficial, a leitura de Parquet ZSTD com checksum e a publicação via backend local do Rclone foram testados. O Base Q4_K_M instalado no Ollama teve os IDs FIM/EOS conferidos e foi avaliado em cinco linhas do holdout legado. O projeto ainda não validou treinamento real na T4, retomada de treino interrompido, envio autenticado ao Drive nem qualidade de um GGUF de adaptador treinado no Colab. [Resultados registrados](https://github.com/aurea-research/research/blob/main/docs/resultados-pipeline.md)
