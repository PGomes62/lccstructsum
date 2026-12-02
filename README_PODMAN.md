# StrucSum v1.2 — Fedora + Podman

Esta versão acrescenta a infraestrutura de containers à v1.1. Os scripts Python, JSONs de configuração, dados e prompts originais permanecem byte a byte iguais. Consulte `README.md` para a metodologia e suas limitações. A versão 1.2 não implica novas inferências ou uma replicação integral do artigo.

## 1. Instalar e construir

No Fedora, em um terminal de usuário comum:

```bash
sudo dnf install podman
podman --version
cd /caminho/do/projeto
./build.sh
```

Se a extração do ZIP não preservar os modos executáveis: `chmod +x build.sh run.sh evaluate.sh test-container.sh`. Não execute os wrappers com sudo. A imagem `strucsum:v1.2` contém Python 3.11 e NumPy; o LLM não está dentro dela. O Podman baixa a imagem-base e as dependências durante o build. `./build.sh eval` constrói a segunda imagem, `strucsum-eval:v1.2`, com ROUGE, BERTScore, SummaC e PyTorch CPU. `./build.sh all` constrói ambas. A imagem de avaliação demanda mais espaço e acesso à internet; não é necessária para gerar os resumos.

## 2. Validar localmente, sem LLM

```bash
./run.sh --dry-run
./test-container.sh
```

Esperado: 20 documentos, 100 prompts e auditorias bem-sucedidas; seis testes originais, incluindo servidor HTTP simulado. O modo dry-run não realiza inferências. Diferenças de arquitetura/BLAS podem afetar comparações junto ao limiar; não ignore eventuais erros de auditoria.

## 3. Configurar o LM Studio

Edite os dois arquivos **config.json** e **config_baseline.json** no host (não dentro do container). Exemplo ilustrativo — substitua os valores pelos reais:

```json
"base_url": "http://192.168.1.100:1234/v1",
"model": "ID_EXATO_DO_MODELO"
```

No servidor, carregue o modelo Instruct, habilite o acesso pela rede local e inicie o servidor. Use somente uma rede confiável e permita a porta no firewall apenas para os clientes autorizados. Não publique a API diretamente na internet.

```bash
./run.sh --list-models
```

Copie o identificador da lista para `model`. O argumento `--base-url` pode substituir temporariamente o endereço. Se o servidor exigir autenticação, antes de executar use `read -rs -p 'Token LM Studio: ' LM_API_TOKEN; echo; export LM_API_TOKEN`; após o uso, `unset LM_API_TOKEN`. O wrapper passa a variável ao container sem gravá-la no JSON. Não versione tokens. Configure e registre externamente a janela de contexto, versão do servidor, checkpoint e quantização; o modelo recomendado pela família original é Llama 3.1 70B Instruct, mas a variante local não é necessariamente equivalente à API do artigo.

**Se o LM Studio estiver no próprio Fedora:** com o servidor ouvindo em uma interface acessível, tente `http://host.containers.internal:1234/v1`. Caso esteja ouvindo apenas no loopback, use `http://localhost:1234/v1` e execute, por exemplo:

```bash
STRUCSUM_NETWORK=host ./run.sh --list-models
STRUCSUM_NETWORK=host ./run.sh --limit 1 --output-dir results/teste
```

O modo host compartilha a rede do host e reduz o isolamento; deixe a rede padrão para o servidor remoto. O pipeline não abre portas de entrada.

## 4. Gerar sumarizações

```bash
# 1 documento x 5 condições, pasta isolada
./run.sh --limit 1 --output-dir results/teste

# 20 documentos x 5 condições (inclui baseline)
./run.sh

# Alternativa: somente 20 documentos x 2 condições
./run.sh --config config_baseline.json
```

O completo salva em `results/extensao_local/`; o baseline em `results/baseline_local/`. Não é necessário rodar os dois. Para retomar, repita exatamente o mesmo comando, com os mesmos dados, código, modelo e parâmetros. Use `--output-dir results/NOVA_PASTA` para uma configuração ou coorte diferente. O teste de um documento não pode ser retomado na mesma pasta como experimento de 20 documentos. Se parar com Ctrl+C ou desligamento abrupto, confira `podman ps` e outros processos antes de remover eventual `.running.lock` da pasta correspondente; nunca remova um lock de uma execução ativa.

## 5. Avaliar resultados

Após concluir a inferência (não rode a avaliação simultaneamente na mesma pasta):

```bash
./build.sh eval
# ROUGE-2 e ROUGE-L
./evaluate.sh --run-dir results/extensao_local
# BERTScore adicional
./evaluate.sh --run-dir results/extensao_local --bert --device cpu
# Todas as métricas implementadas
./evaluate.sh --run-dir results/extensao_local --bert --summac --device cpu
```

Troque `--run-dir` por `results/baseline_local` ou `results/teste` conforme a execução. A avaliação padrão usa CPU. O primeiro uso de BERTScore e SummaC baixa checkpoints do Hugging Face; o cache fica em `.cache/strucsum/`. Não há suporte CUDA configurado nesta versão; a GPU remota do LM Studio não é usada pelo avaliador. SummaC em CPU pode ser lento. Os arquivos `evaluation/*.csv` são sobrescritos ao executar a avaliação novamente, e `evaluation_manifest.json` descreve as métricas daquela execução. Preserve cópias se precisar comparar rodadas de avaliação. SummaC usa os limites internos padrão da biblioteca; esta entrega não altera o avaliador original.

## 6. Persistência, SELinux e Git

- `data/`: montada como somente leitura.
- `config.json` e `config_baseline.json`: montados como somente leitura, alterações no host valem na próxima execução.
- `results/`: leitura/escrita; CSVs, prompts, respostas e manifestos ficam no host.
- `.cache/strucsum/`: leitura/escrita apenas no avaliador.

Use caminhos relativos ao projeto, com `data_dir` dentro de `data/` e `output_dir` dentro de `results/`. Os wrappers montam apenas essas pastas e os dois JSONs originais. Para outros JSONs, monte explicitamente o arquivo adicional. Não grave resultados fora de `results/`, pois serão descartados com o container. Os volumes usam `:z` para rotulagem SELinux compartilhada entre as imagens. Use em pasta própria do projeto, não em diretórios de sistema ou compartilhamentos que não suportam relabel. `--userns=keep-id` preserva permissões do usuário normal. Não desabilite SELinux para resolver problemas de permissão. O `--rm` exclui o container, não os dados do host.

Para atualizar o repositório existente, use o pacote incremental e copie somente os novos arquivos para a raiz atual da v1.1. Preserve seus JSONs locais e resultados. O `.gitignore` fornecido é exemplo: se já existir um, mescle as regras em vez de sobrescrever. O Git não ignora automaticamente arquivos já rastreados. Não faça commit de resultados ou credenciais por engano. Após revisar `git status` e `git diff`, faça o commit dos novos arquivos e `git push`.

## 7. Limitações e validação

As dependências diretas foram escolhidas para um ambiente Python 3.11, CPU; o NumPy foi fixado em 2.3.5, versão usada nos testes locais desta entrega. As imagens não são locks integrais de dependências: a tag base, dependências transitivas e os checkpoints remotos podem variar. O build da imagem de avaliação baixa o checkpoint oficial do SummaC e testa imports e inicialização do módulo. Não baixa os modelos grandes do Hugging Face até a avaliação. Para reprodutibilidade mais forte, registre os digests das imagens e revisões dos modelos efetivamente usados, além dos manifests já gerados pelo pipeline.

Não foi possível executar um build real de Podman neste ambiente; a compatibilidade do build e da avaliação completa ainda deve ser validada no Fedora. Nenhuma inferência real foi executada. Veja `VALIDACAO_PODMAN.md` para os testes realizados.

Referências de infraestrutura: https://docs.podman.io/en/stable/markdown/podman-run.1.html ; https://github.com/tingofurro/summac
