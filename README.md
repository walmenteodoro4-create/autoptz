<div align="center">

# WITA CAM

**Cameraman virtual para câmeras PTZ — selecione o pregador e deixe o sistema acompanhar sua movimentação automaticamente, com processamento local.**

[Installation](docs/installation.md) · [Configuration](docs/configuration.md) · [Performance](docs/performance.md) · [Building](docs/building.md) · [Architecture](docs/architecture.md) · [Troubleshooting](docs/troubleshooting.md)

</div>

---

WITA CAM é um aplicativo desktop multiplataforma, derivado do projeto open-source AutoPTZ (Qt Widgets / PySide6), que executa
um pipeline de visão computacional em tempo real por câmera — **detectar → rastrear → reidentificar → estimar pose →
enquadrar → controlar PTZ** — e envia comandos suaves de pan/tilt/zoom para manter a câmera
enquadrada na pessoa selecionada. O objetivo é oferecer operação ao vivo com múltiplas câmeras, identidade persistente
mesmo durante oclusões e funcionamento degradado quando um modelo ou
dispositivo estiver indisponível (mantendo a pré-visualização sempre que possível).

## Recursos principais

- **Múltiplas câmeras** — cada câmera executa seu próprio processo de trabalho; as identidades são mantidas por
  câmera, sem misturar os alvos entre câmeras.
- **Rastreamento por identidade** — selecione uma pessoa para torná-la o alvo; reconhecimento facial opcional
  e reidentificação visual ajudam a recuperar a pessoa correta após oclusões.
- **Controle PTZ suave** — previsão de movimento, suavização e controle de velocidade
  para evitar movimentos bruscos, zoom fixo por padrão e
  manutenção do enquadramento quando o alvo desaparece temporariamente.
- **Processamento local** — ONNX Runtime seleciona o melhor acelerador disponível
  (Apple CoreML, NVIDIA TensorRT/CUDA, Windows DirectML, Intel OpenVINO ou CPU)
  com ajustes específicos por plataforma. Consulte a documentação de desempenho.
- **Protocolos PTZ** — VISCA por USB, VISCA por IP, ONVIF e NDI.

## Iniciar a partir do código-fonte

Requer **Python 3.12 ou superior**. O WITA CAM mantém atualmente o pacote Python `autoptz` da base original para preservar compatibilidade durante esta fase de desenvolvimento.

```bash
git clone -b wita-cam/development https://github.com/walmenteodoro4-create/autoptz.git
cd autoptz

# Crie o ambiente virtual na raiz do projeto (não dentro da pasta autoptz/)
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Instalação completa (detecção + rastreamento + interface):
python tools/install.py --editable

python -m autoptz                # abrir o aplicativo
python -m autoptz --selftest     # verificar os componentes básicos e sair
```

Use **Motor → Modelos...** para baixar e armazenar os modelos de detecção e pose na
pasta de dados do aplicativo. Sem os modelos necessários, o sistema desativa os recursos
afetados e mantém a pré-visualização disponível sempre que possível. Níveis de detecção ausentes
não são baixados ao trocar de nível, a menos que os downloads automáticos estejam
ativados nessa janela.

### Escolhendo o acelerador de processamento

O script `tools/install.py` identifica o sistema operacional e a GPU e mostra os comandos pip antes de
executá-los. Use `--dry-run` para revisar o plano. Arquivos de dependências estáticos não conseguem
detectar CUDA/TensorRT; por isso, ainda é possível escolher explicitamente a versão do ONNX Runtime:

```bash
python tools/install.py --dry-run
python tools/install.py --accelerator nvidia --editable
python tools/install.py --accelerator openvino --editable
python tools/install.py --accelerator cpu --editable
```

Apenas um pacote `onnxruntime*` pode estar instalado por vez — consulte
[Performance](docs/performance.md).

## Instaladores

Os instaladores prontos serão publicados na
[página de versões](https://github.com/walmenteodoro4-create/autoptz/releases): `.dmg` para macOS, 
instalador `.exe` para Windows e `AppImage` para Linux. Para gerar os instaladores, consulte
[docs/building.md](docs/building.md).

Após a instalação, o menu de atualizações verifica e baixa o instalador compatível com o sistema operacional, 
inicia a instalação e fecha o aplicativo para concluir a atualização. Se não houver um instalador
para seu sistema, a página de versões será aberta.

## Documentação

| Documento | Conteúdo |
| --- | --- |
| [Instalação](docs/installation.md) | Código-fonte e instaladores por plataforma. |
| [Configuração](docs/configuration.md) | Ajustes do detector, intervalos, enquadramento, suavização e PTZ. |
| [Desempenho](docs/performance.md) | Matriz de dispositivos e benchmark de aceleração. |
| [Compilação](docs/building.md) | Geração de pacotes e instaladores para cada sistema. |
| [Arquitetura](docs/architecture.md) | Módulos e fluxo de processamento por quadro. |
| [Solução de problemas](docs/troubleshooting.md) | Problemas comuns de detecção, câmera e desempenho. |
| [Contribuição](CONTRIBUTING.md) | Ambiente de desenvolvimento, verificações e branches. |

## Origem, licença e modelos

O WITA CAM é um projeto derivado do [AutoPTZ](https://github.com/AutoPTZ/autoptz), de Stevenson Chittumuri. O projeto-base é licenciado sob GNU Affero General Public License v3.0. Como obra derivada, o WITA CAM preserva os avisos e deve cumprir os termos dessa licença. Consulte
[LICENSE.md](LICENSE.md) e [NOTICE.md](NOTICE.md) para avisos de modelos e
dependências opcionais de terceiros.
