# Releasing LlamaFFM

## Once: set up Maven Central

1. Sign in at [central.sonatype.com](https://central.sonatype.com) **with GitHub**, as `Utilitron`. This gives you the verified namespace `io.github.utilitron`. Check it under *Publish > Namespaces*.
2. Create a user token on the account page. It has a username and a password.
3. Create a signing key, and publish its public half:
   ```bash
   gpg --full-generate-key                                  # RSA, 4096 bits, with a passphrase
   gpg --list-secret-keys --keyid-format long               # shows the key id
   gpg --keyserver keyserver.ubuntu.com --send-keys KEY_ID
   gpg --armor --export-secret-keys KEY_ID > signing-key.asc
   ```
   Keep a backup of the key and its passphrase, and delete `signing-key.asc` after the next step.
4. In both repositories, LlamaFFM and LlamaFFM-SpringAI, create an environment called `maven-central` under *Settings > Environments*, and add these secrets to it:

   | Secret | Value |
   |--------|-------|
   | `CENTRAL_USERNAME` | Username of the user token |
   | `CENTRAL_PASSWORD` | Password of the user token |
   | `MAVEN_GPG_KEY` | Contents of `signing-key.asc` |
   | `MAVEN_GPG_PASSPHRASE` | Passphrase of the key |

5. Run the workflow [Check release setup](.github/workflows/check-release-setup.yml) in both repositories. It checks the key and the token without uploading anything. Run it again after you replace one. If the key is a new one, change its fingerprint in the workflow first.

## Moving to another llama.cpp build

```bash
python3 native/fetch.py --build 13800
```

This downloads that build's release files for every platform, and updates the build and checksums in `native/llama-cpp.json`. Commit that file; the libraries themselves are not committed. Then compare the structs in `LlamaBindings` with the build's `include/llama.h`, update the build named in the README, and run the integration tests.

## Every release

1. Set the release version in `pom.xml` (without `-SNAPSHOT`), merge it, and tag the commit, such as `v1.1.0`.
2. Run the workflow [Upload release to Maven Central](.github/workflows/release.yml) on the tag. It tests on every platform, builds the jar with all libraries, signs it and uploads it.
3. Look at the upload under *Publish > Deployments* on central.sonatype.com, and press **Publish**. A published version can never be changed or deleted.
4. Update the version in the README's install steps. For 1.1.0, merge [pull request 28](https://github.com/Utilitron/LlamaFFM/pull/28), which rewrites them for Maven Central.
5. Release LlamaFFM-SpringAI after it, because it depends on LlamaFFM.

The jar is about 46 MB, mostly llama.cpp. Maven Central [limits how much a project publishes per month](https://central.sonatype.org/publish/maven-central-publishing-limits/), so avoid more than one release a month where you can.

To see what a release contains without uploading anything, set `MAVEN_GPG_KEY` and `MAVEN_GPG_PASSPHRASE` and run `mvn clean verify -Prelease,central`.
