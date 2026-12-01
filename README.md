# SCRUM-10 — StrucSum v1.1 (protocolo do artigo)

## Escopo e fidelidade
Referência: StrucSum, arXiv:2505.22950v2, seções 3.2–3.4, 4.1–4.2, Apêndice A, página 12 do PDF original. https://arxiv.org/pdf/2505.22950v2

Vanilla e NAP puro seguem os exemplos do Apêndice A: instruções em inglês, alvo médio de 7 nós, numeração 1-based, vizinhos diretos listados sem pesos, centralidades, mascaramento ou limite artificial. A saída é JSON de IDs; o resumo é reconstruído em ordem documental. Sem restrição de saída por schema. Temperatura 0, top_p 1, max_tokens 100. Penalidades 0 (também no código público).

Convenções não especificadas no artigo: separação das mensagens em system/user conforme rótulos do Apêndice A, quebras de linha, representação de nó isolado como `Neighbors: None`, ordem crescente dos IDs vizinhos. Aspas tipográficas seguem o PDF. Rejeitamos respostas vazias, duplicatas, IDs inválidos e respostas truncadas; registramos erros e respostas brutas. Isso é um controle operacional nosso, não uma regra publicada de seleção. O script não impõe quantidade exata de IDs. Repetir tentativas inválidas pode influenciar taxas de sucesso; reportar falhas e tentativas. Nenhum texto de referência é enviado ao modelo.

### Divergência com o repositório público
https://github.com/HaohanYuan01/StrucSum/blob/main/run_strucsum.py (consultado em 01/12/2026)
O código público usa outro template, permite listas de 1, 2 e 3 hops, limita cada lista a 20 vizinhos com indicação de excedente, ativa máscara nas três combinações publicadas e define COVERAGE_RATIO=0.9. A variável MODEL_NAME indica gpt-4.1-mini, mas a chamada usa AZURE_DEPLOYMENT_NAME. Não inferimos que essa versão corresponda à execução da Tabela 2. O arquivo de pré-processamento indicado no README não pôde ser acessado na consulta. Nesta versão seguimos o paper, não as combinações do repositório. Para reproduzir precisamente as execuções dos autores, é necessário confirmar commit/configuração efetivamente utilizados.

### O que não está replicado integralmente
- Piloto de 10 documentos por dataset, seed 42, provenientes dos nossos 400 GraphML. O paper relata amostras de 200 documentos por dataset para desenvolvimento e teste; a identidade exata dos documentos e splits não foi confirmada.
- Embeddings cacheados all-MiniLM-L6-v2, com a política de grafos já auditada; revisão exata do checkpoint e equivalência de pré-processamento com os autores não confirmadas.
- LM Studio permite testar modelos locais, mas não reproduz GPT-4o-mini/GPT-4o locais. LLaMA 3.1 70B Instruct é opção da família usada no artigo, porém quantização/backend podem divergir do serviço NVIDIA original.
- Avaliação usa ROUGE F1 com stemming, BERTScore roberta-large e SummaCConv opcionais; não foi confirmada a configuração exata das métricas dos autores. FactCC, demais métricas do artigo, CAP, CGM e Multi-News fora desta versão.
- Não há verificação automática de truncamento de entrada pelo backend. Configure janela suficiente e confirme nos logs do servidor. O limite de 100 tokens é de saída. Modelos com raciocínio interno podem não caber nesse orçamento.
- Nenhuma inferência real ou avaliação científica executada; os testes HTTP são simulados.

## Execução (Linux, Python >= 3.11)
Execute na raiz desta pasta.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --dry-run
python -m unittest discover -s tests -v
python export_prompts.py --output prompts
```

Os 100 prompts já estão em `prompts/`, em JSON (mensagens reais) e TXT (leitura). `prompts/audit.csv` contém hashes, número de nós, arestas, referências de vizinhos e resultado da auditoria. A auditoria recompõe a adjacência e enumera cada vizinho; verifica texto, ordem e invariância das instruções entre os NAP. `tests/test_pipeline.py` inclui teste de template, nó isolado, vizinhos indiretos excluídos, seleção de quantidade variável e teste simulado de retomada.

Carregue modelo Instruct e inicie servidor LM Studio na aba Developer. Confira janela de contexto, modelo e quantização. Liste IDs:

```bash
python main.py --list-models
```

Teste de um documento (Vanilla + 4 NAP):

```bash
python main.py --model 'ID_DO_MODELO' --limit 1 --output-dir results/teste_v11
```

Baseline local isolado (20 docs x 2):

```bash
python main.py --config config_baseline.json --model 'ID_DO_MODELO'
```

Experimento pareado completo (inclui baseline e extensão, 20 docs x 5; preferível rodar uma única vez para análise comparável):

```bash
python main.py --model 'ID_DO_MODELO'
```

Servidor remoto: acrescente `--base-url http://IP:1234/v1`. Token de autenticação opcional: variável LM_API_TOKEN. O script chama API HTTP, salva o prompt e respostas, e retoma com o mesmo comando; alterações de código/dados/config exigem nova pasta. Não reutilize pastas da v1.0. Registre versão do LM Studio, checkpoint, quantização, janela e configuração de truncamento externamente. `config_baseline.json` é baseline de metodologia local, não replicação integral do paper. `config.json` compara Vanilla, NAP fixo (.6 Arxiv/.7 PubMed), antes, depois e pico de suscetibilidade; as últimas três condições são extensões.

## Avaliação

```bash
pip install rouge-score
python evaluator.py --run-dir results/extensao_local
# Opcional: instalar métricas adicionais em ambiente compatível
pip install -r requirements-eval.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
python evaluator.py --run-dir results/extensao_local --bert --summac --device cuda
```

Use `--device cpu` se necessário. Para baseline separado, troque pasta por `results/baseline_local`.

Saídas: `summaries.csv` (status, IDs, n_selected, resumo, tokens, tempo), `jobs/*/prompt.json`, `attempt_*.json` e `result.json`, `run_manifest.json`; `evaluation/per_document.csv`, `aggregate.csv`, `paired_vs_nap_fixo.csv`, `paired_aggregate.csv`, `evaluation_manifest.json`. Métricas 0–1, resultados válidos apenas; examine falhas e quantidade de pares antes de interpretar. Compare n_selected e comprimento dos resumos, pois o alvo é médio e não exato. Para publicação, usar amostra completa, mesmas condições entre fixo/dinâmico e incerteza estatística pareada.

## Preparação de nova amostra
O piloto já acompanha o pacote. Para ampliar, use `python prepare_data.py --source /caminho/dos/arquivos --output data/nova --per-dataset 200 --seed 42`, com `graphs_.zip`, `indice_embeddings.csv`, `embeddings_minilm.npy` e `scrum6_auditoria_politica_v1/resultados/resultados_400_politica_v1_auditados.csv` disponíveis; aponte `data_dir` para a nova pasta em uma cópia da configuração. Não afirmar que corresponde aos splits do paper sem verificar.
