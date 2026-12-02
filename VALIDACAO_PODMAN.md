# Validação da entrega v1.2

## Executado neste ambiente

- Comparação byte a byte de todos os arquivos extraídos do ZIP original `SCRUM10_StrucSum_v1_1.zip`: nenhum arquivo original foi modificado.
- Python local 3.13.5 / NumPy 2.3.5 (não o Python 3.11 do Containerfile).
- `python main.py --dry-run`: 20 documentos, 100 prompts, auditoria de grafos aprovada. Maior prompt: 61.778 caracteres (não tokens).
- `python main.py --config config_baseline.json --dry-run`: 20 documentos, 40 prompts, auditoria aprovada. Maior prompt: 56.969 caracteres.
- `python -m unittest discover -s tests -v`: 6/6 testes passaram, incluindo a API HTTP simulada, resposta inválida e retomada.
- `bash -n` em todos os scripts shell: sem erros de sintaxe.
- Verificações de argumentos dos wrappers com executável Podman simulado: build de inferência e avaliação, build das duas imagens, execução com limite, rede host e passagem da variável de autenticação sem inserir seu valor nos argumentos, avaliação e testes. Isso verifica os comandos gerados, não o runtime Podman.

## Pendente de execução real no Fedora

- `./build.sh` e `./build.sh eval`: Podman/Docker não estão instalados no ambiente de criação do ZIP. Não há imagens OCI pré-construídas neste pacote.
- `./run.sh --dry-run` e `./test-container.sh` dentro do container: verificar dependências, BLAS, permissões rootless e SELinux reais.
- `./run.sh --list-models` e teste de um documento contra o LM Studio real.
- Avaliação real com ROUGE, BERTScore e SummaC, inclusive downloads e compatibilidade das dependências da imagem de avaliação. O Containerfile inclui verificações de instalação e inicialização de SummaCConv no build, mas elas ainda não foram executadas.

Não há resultados de inferência ou métricas científicas novos. As versões diretas de dependências são uma escolha de infraestrutura, não uma confirmação de equivalência ao ambiente dos autores do artigo.
