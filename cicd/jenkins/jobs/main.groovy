#!/usr/bin/env groovy

multibranchPipelineJob('kokkos') {
  displayName('kokkos')
  description('Kokkos project building')

  branchSources {
    branchSource {
      source {
        github {
          id('kokkos')
          repoOwner('nextsilicon')
          repository('kokkos')
          repositoryUrl('https://github.com/nextsilicon/kokkos.git')
          configuredByUrl(true)
          credentialsId('github-app-jenkins')

          traits {
            gitHubBranchDiscovery {
              strategyId(0)
            }

            gitHubPullRequestDiscovery {
              strategyId(2)
            }

            headWildcardFilter {
              includes('ns_develop PR-*')
              excludes("")
            }

            cloneOption {
              extension {
                noTags(false)
                honorRefspec(true)
                shallow(true)
                reference('')
                timeout(10)
              }
            }

            submoduleOption {
              extension {
                recursiveSubmodules(true)
                parentCredentials(true)
                shallow(true)
                depth(1)
              }
            }

            localBranch()

            gitHubSshCheckout {
              credentialsId('github-ssh-key')
            }

            refSpecs {
              templates {
                refSpecTemplate {
                  value('+refs/heads/*:refs/remotes/@{remote}/*')
                }
              }
            }
          }
        }
      }
      buildStrategies {
        gitHubCommitMessageBranchBuildStrategy {
            pattern('\\[(skip-ci|ci-skip)\\]')
        }
      }
      strategy {
        allBranchesSame {
          props {
            // No automatic SCM builds. PR-head runs are started by the
            // CI:PR-HEAD / CI:SKIP-PR-HEAD labels, which are set by
            // .github/workflows/pull-request-trigger.yml (skips draft PRs)
            // or manually.
            suppressAutomaticTriggering {
              strategy("NONE")
              triggeredBranchesRegex('^$')
            }
            triggerPRCommentBranchProperty {
              commentBody('(?<!`)\\[ci-.*\\](?!`)')
              addReaction(true)
            }
            // NONE so that labels added by the workflow (github-actions[bot],
            // which has no repo permission) are accepted.
            triggerPRLabelBranchProperty {
              label('CI:PR-HEAD|CI:SKIP-PR-HEAD')
              minimumPermissions('NONE')
            }
          }
        }
      }
    }
  }



  factory {
    workflowBranchProjectFactory {
      scriptPath('cicd/jenkins/pipelines/main.groovy')
    }
  }

  triggers {
    periodicFolderTrigger {
      interval('7d')
    }
  }
  orphanedItemStrategy {
    discardOldItems {
      daysToKeep(14)
    }
  }
}
