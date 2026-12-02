import {
  ActionIcon,
  Avatar,
  Box,
  Group,
  Image,
  AppShell as MantineAppShell,
  Menu,
  NavLink,
  ScrollArea,
  Select,
  Stack,
  Text,
  UnstyledButton,
  useComputedColorScheme,
  useMantineColorScheme,
} from '@mantine/core'
import { useDisclosure } from '@mantine/hooks'
import {
  ArchiveIcon,
  BrainIcon,
  CaretDownIcon,
  CubeIcon,
  DatabaseIcon,
  FoldersIcon,
  GearIcon,
  ListIcon,
  MoonIcon,
  SignOutIcon,
  SquaresFourIcon,
  SunIcon,
} from '@phosphor-icons/react'
import Logo from '@public/assets/CTU_logo.png'
import { UploadTray } from '@public/components/dataset/UploadTray'
import { LinkNavLink, SectionLabel } from '@public/components/ui'
import { logout } from '@public/lib/api/generated/auth/auth'
import { isAdmin, sessionQueryOptions } from '@public/lib/auth'
import { projectDetailQueryOptions, useProjects } from '@public/lib/queries'
import type { ProjectDetail } from '@public/store/types'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useLocation, useMatch, useNavigate } from '@tanstack/react-router'
import type { ReactNode } from 'react'
import { ADMIN_NAV_ITEMS, isAdminNavActive } from './adminNav'

const hasReadyVersion = (project: ProjectDetail) =>
  project.dataset?.versions?.some((v) => v.status === 'ready') ?? false

interface ProjectNavItem {
  label: string
  icon: typeof DatabaseIcon
  to:
    | '/project/$projectId'
    | '/project/$projectId/data'
    | '/project/$projectId/snapshots'
    | '/project/$projectId/training'
  /** Overview must match exactly; everything else matches by prefix. */
  exact?: boolean
  disabled?: (project: ProjectDetail) => boolean
}

/** The project's flow, top to bottom. */
const PROJECT_NAV_ITEMS: ProjectNavItem[] = [
  { label: 'Overview', icon: SquaresFourIcon, to: '/project/$projectId', exact: true },
  { label: 'Data', icon: DatabaseIcon, to: '/project/$projectId/data' },
  { label: 'Snapshots', icon: ArchiveIcon, to: '/project/$projectId/snapshots' },
  {
    label: 'Training',
    icon: BrainIcon,
    to: '/project/$projectId/training',
    disabled: (project) => !hasReadyVersion(project),
  },
]

function ProjectSwitcher({
  projectId,
  fullWidth = false,
  onSwitched,
}: {
  projectId: string | undefined
  /** Fill the container (the phone sidebar) instead of the header's fixed width. */
  fullWidth?: boolean
  onSwitched?: () => void
}) {
  const navigate = useNavigate()
  const { data } = useProjects()
  const projects = data?.projects ?? []

  return (
    <Group gap="xs" wrap="nowrap">
      <Select
        size="xs"
        w={fullWidth ? '100%' : 220}
        searchable
        placeholder="Select project"
        aria-label="Switch project"
        leftSection={<FoldersIcon size={14} />}
        data={projects.map((p) => ({ value: p.id, label: p.name }))}
        value={projectId ?? null}
        onChange={(id) => {
          if (!id) return
          navigate({ to: '/project/$projectId', params: { projectId: id } })
          onSwitched?.()
        }}
        nothingFoundMessage="No projects"
      />
    </Group>
  )
}

export function AppShell({ children }: { children: ReactNode }) {
  const location = useLocation()
  const navigate = useNavigate()
  const queryClient = useQueryClient()

  const [mobileOpened, { toggle: toggleMobile, close: closeMobile }] = useDisclosure()
  const [desktopOpened, { toggle: toggleDesktop }] = useDisclosure(true)
  const { data: user } = useQuery(sessionQueryOptions)
  const { setColorScheme } = useMantineColorScheme()
  // "auto" follows the operating system, so the scheme actually on screen is the computed one; the toggle flips that.
  const colorScheme = useComputedColorScheme('dark')
  // An admin's shell is the admin area only: no project switcher, project nav, models or settings.
  const adminOnly = isAdmin(user ?? null)
  const toggleColorScheme = () => setColorScheme(colorScheme === 'dark' ? 'light' : 'dark')

  // AppShell sits above the project route, so it can't read that route's loader — this
  // non-throwing match is undefined outside /project/$projectId.
  const projectMatch = useMatch({ from: '/_app/project/$projectId', shouldThrow: false })
  const projectId = projectMatch?.params.projectId
  const { data: projectData } = useQuery({
    ...projectDetailQueryOptions(projectId ?? ''),
    enabled: !!projectId,
  })
  const activeProject = projectData?.project

  const handleLogout = async () => {
    await logout().catch(() => undefined) // the cookies are cleared server-side; a network failure must not trap the user
    queryClient.clear() // drop the previous user's cached data
    queryClient.setQueryData(sessionQueryOptions.queryKey, null)
    navigate({ to: '/login' })
  }

  const initials = (user?.name ?? 'U')
    .split(/\s+/)
    .map((w) => w[0])
    .join('')
    .slice(0, 2)
    .toUpperCase()

  return (
    <MantineAppShell
      header={{ height: 48 }}
      navbar={{
        width: 208,
        breakpoint: 'sm',
        collapsed: { mobile: !mobileOpened, desktop: !desktopOpened },
      }}
      padding={0}
    >
      {/* ─── Header ─── */}
      <MantineAppShell.Header>
        <Group h="100%" px="md" justify="space-between" wrap="nowrap">
          <Group gap="md" wrap="nowrap">
            <ActionIcon variant="subtle" color="gray" hiddenFrom="sm" onClick={toggleMobile} aria-label="Toggle menu">
              <ListIcon size={18} />
            </ActionIcon>
            <ActionIcon
              variant="subtle"
              color="gray"
              visibleFrom="sm"
              onClick={toggleDesktop}
              aria-label="Toggle sidebar"
            >
              <ListIcon size={18} />
            </ActionIcon>
            <Link
              to={adminOnly ? '/admin' : '/projects'}
              aria-label="CTU OmniTrain home"
              style={{ color: 'inherit', textDecoration: 'none' }}
            >
              <Group gap={8} wrap="nowrap">
                <Image src={Logo} alt="" w={28} h={28} fit="contain" flex="none" />
                <Text fw={600} size="md" style={{ letterSpacing: 0.3 }}>
                  CTU OmniTrain
                </Text>
              </Group>
            </Link>
            {/* On a phone the header has no room for it: the same switcher is at the top of the sidebar. */}
            {!adminOnly && (
              <Box visibleFrom="sm">
                <ProjectSwitcher projectId={projectId} />
              </Box>
            )}
          </Group>

          <Group gap="xs" wrap="nowrap">
            <ActionIcon variant="subtle" color="gray" onClick={toggleColorScheme} aria-label="Toggle color scheme">
              {colorScheme === 'dark' ? <SunIcon size={16} /> : <MoonIcon size={16} />}
            </ActionIcon>

            <Menu shadow="md" width={200} position="bottom-end">
              <Menu.Target>
                <UnstyledButton>
                  <Group gap="xs" wrap="nowrap">
                    <Avatar size="sm" radius="xl" color="cyan">
                      {initials}
                    </Avatar>
                    <Text size="sm" fw={500} visibleFrom="sm">
                      {user?.name ?? 'User'}
                    </Text>
                    <CaretDownIcon size={12} />
                  </Group>
                </UnstyledButton>
              </Menu.Target>
              <Menu.Dropdown>
                {!adminOnly && (
                  <>
                    <Menu.Item leftSection={<GearIcon size={14} />} onClick={() => navigate({ to: '/settings' })}>
                      Settings
                    </Menu.Item>
                    <Menu.Divider />
                  </>
                )}
                <Menu.Item leftSection={<SignOutIcon size={14} />} color="red" onClick={handleLogout}>
                  Sign out
                </Menu.Item>
              </Menu.Dropdown>
            </Menu>
          </Group>
        </Group>
      </MantineAppShell.Header>

      {/* ─── Navbar ─── */}
      <MantineAppShell.Navbar p="xs">
        <MantineAppShell.Section grow component={ScrollArea} scrollbarSize={4}>
          <Stack gap={2}>
            {!adminOnly && (
              <Box hiddenFrom="sm" pb={4}>
                <ProjectSwitcher projectId={projectId} fullWidth onSwitched={closeMobile} />
              </Box>
            )}
            {adminOnly ? (
              <>
                <SectionLabel px="xs" pb={2}>
                  Administration
                </SectionLabel>
                {ADMIN_NAV_ITEMS.map((item) => {
                  const active = isAdminNavActive(item, location.pathname)
                  return (
                    <LinkNavLink
                      key={item.to}
                      to={item.to}
                      // The Overview entry is the index route: it must not count as "current" on every sub-page.
                      activeOptions={{ exact: item.to === '/admin' }}
                      label={item.label}
                      leftSection={<item.icon size={18} />}
                      active={active}
                      onClick={closeMobile}
                      variant="light"
                    />
                  )
                })}
              </>
            ) : (
              <>
                <LinkNavLink
                  to="/projects"
                  label="All projects"
                  leftSection={<FoldersIcon size={18} />}
                  active={location.pathname === '/projects' || location.pathname === '/projects/'}
                  onClick={closeMobile}
                  variant="light"
                />
                <LinkNavLink
                  to="/imported-models"
                  label="Imported models"
                  leftSection={<CubeIcon size={18} />}
                  active={location.pathname === '/imported-models' || location.pathname.startsWith('/imported-models/')}
                  onClick={closeMobile}
                  variant="light"
                />
              </>
            )}
            {activeProject && (
              <>
                <SectionLabel px="xs" pt="sm" pb={2} truncate>
                  {activeProject.name}
                </SectionLabel>
                {PROJECT_NAV_ITEMS.map((item) => {
                  const resolvedPath = item.to.replace('$projectId', activeProject.id)
                  const isActive = item.exact
                    ? location.pathname === resolvedPath || location.pathname === `${resolvedPath}/`
                    : location.pathname === resolvedPath || location.pathname.startsWith(`${resolvedPath}/`)

                  // Not available yet (Training before a snapshot is ready): a plain, disabled row. A link would
                  // still be focusable and would open a page that has nothing to show.
                  if (item.disabled?.(activeProject)) {
                    return (
                      <NavLink
                        key={item.to}
                        label={item.label}
                        leftSection={<item.icon size={18} />}
                        variant="light"
                        disabled
                      />
                    )
                  }
                  return (
                    <LinkNavLink
                      key={item.to}
                      to={item.to}
                      params={{ projectId: activeProject.id }}
                      // Overview is the project's index route: exact, or it is "current" on every page of the project.
                      activeOptions={{ exact: !!item.exact }}
                      label={item.label}
                      leftSection={<item.icon size={18} />}
                      active={isActive}
                      onClick={closeMobile}
                      variant="light"
                    />
                  )
                })}
              </>
            )}
          </Stack>
        </MantineAppShell.Section>

        <MantineAppShell.Section>
          <Box px="xs" py={4}>
            <Text size="xs" c="dimmed">
              CTU OmniTrain v1.5
            </Text>
          </Box>
        </MantineAppShell.Section>
      </MantineAppShell.Navbar>

      {/* ─── Main ─── */}
      <MantineAppShell.Main>
        {/* Every page shares one centred, width-capped column, so wide screens do not stretch content edge to edge. */}
        <div className="page-container">{children}</div>
        {/* Outside the pages, so an upload keeps running (and stays visible) while the user moves around. */}
        <UploadTray />
      </MantineAppShell.Main>
    </MantineAppShell>
  )
}
