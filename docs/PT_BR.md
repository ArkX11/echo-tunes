# Fork pt-BR com IA (Meu Som)

Fork não oficial do [echo-tunes](https://github.com/denzilrdz/echo-tunes)
(MIT, de Denzil Rodrigues) com uma camada de IA gratuita para interpretar
fala livre em português brasileiro numa Echo.

## O que muda em relação ao original

- Modelo de interação pt-BR enxuto
  (`skill-package/interactionModels/custom/pt-BR.json`), nome de invocação
  **meu som**: a skill pergunta “O que você quer ouvir?” e a resposta chega
  como texto livre.
- Uma IA gratuita interpreta a resposta: playlist só quando você fala
  “playlist” antes ou só o nome dela; qualquer outra coisa é música
  individual; na dúvida é música, conversa só com pergunta clara. Ela
  também responde perguntas em português, com memória curta de 3 trocas.
- Ordem de provedores (todos gratuitos, chaves suas):
  Groq `openai/gpt-oss-120b` → Groq `openai/gpt-oss-20b` →
  Gemini `gemini-3.5-flash-lite` → Gemini `gemini-2.5-flash-lite` →
  casamento aproximado local. Sem chave nenhuma, só o casamento local
  funciona.
- Busca de música anônima (a conta logada fica só para a biblioteca),
  biblioteca primeiro, título acima da fama, número no título é outra
  música (“Tipo Kisame” ≠ “Tipo Kisame 2”), estilo alternativo não pedido
  (metal/hoodtrap/bregão) perde para a original, rejeição aprendida com
  pausa/pulo rápido, loop repete a música atual e desliga ao pedir outra,
  capa quadrada na tela de Echo Show.
- Respostas faladas em pt-BR.

## Chaves de IA (gratuitas, suas)

Crie as chaves nos sites da Groq e do Google AI Studio e forneça de uma
destas formas — nunca cole chave em chat, issue ou commit:

- variáveis de ambiente `GROQ_API_KEY` e `GEMINI_API_KEY`, ou
- arquivos `~/.config/echo-tunes/groq.key` e
  `~/.config/echo-tunes/gemini.key`, permissão 600.

Limites gratuitos conferidos em 2026-12-29: Groq 10 pedidos/min e
100/dia por modelo; Gemini Flash-Lite 15/min e 500/dia. Limite estourado
cai para o próximo provedor automaticamente.

## Instalação

Siga o [guia original](SETUP.md) (Docker ou nativo). Diferenças:

1. No Alexa Developer Console, crie a skill em **Português (BR)**,
   cole o JSON de `skill-package/interactionModels/custom/pt-BR.json`,
   salve e compile (Build).
2. Aponte o endpoint para o seu servidor (`/alexa`) como no guia.
3. Crie uma **rotina** na Alexa com uma frase que não seja comando nativo
   (ex.: “Alexa, liga meu som”) executando a ação personalizada
   `peça para meu som tocar minha playlist`. Frases nativas como
   “ouvir música” são roubadas pelo serviço padrão da Alexa.
4. Biblioteca/playlists pessoais exigem login da conta
   (`echo-tunes login` ou `login --browser`); sessão de navegador expira
   rápido e precisa ser renovada periodicamente por você.

Opcional: `ECHO_TUNES_MATCHER_DIR` pode apontar para uma pasta com um
`sync.py` expondo `Track` e `score_candidate()` para julgar candidatas da
busca localmente. Sem isso, o score local do próprio fork é usado.

## Avisos

- Projeto pessoal, sem garantia; a skill fica privada em Development na
  sua conta Amazon.
- O servidor precisa estar acordado: PC suspenso derruba a skill.
- Não afilie este fork ao autor original; bugs do fork são do fork.
