import { cleanup, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { GATEWAY_NOT_CONNECTED_MESSAGE } from '@/api/dial-readiness'
import { $composerAttachments, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection, setSessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID, sessionInfo } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

// A phone browser drops its gateway socket while the system file picker is in front. The picked file
// is staged over HTTP, and the eager `file.attach` is then dispatched before the redial has finished.
vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

// Shaped like a chip the composer creates for a dropped file: no occurrence id.
const FILE = { id: 'file:notes.md', kind: 'file' as const, label: 'notes.md', path: '/Users/me/notes.md' }
const ATTACHED = { attached: true, ref_text: '@file:.hermes/attachments/notes.md', uploaded: true }

describe('usePromptActions eager attach across a gateway reconnect', () => {
  beforeEach(() => {
    clearSingleFlightSessionResumeState()
    window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
    setSessions(() => [sessionInfo()])
    $composerAttachments.set([])
    clearNotifications()
    $connection.set({ mode: 'remote' } as never)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true, writable: true,
      value: { readFileDataUrl: vi.fn(async () => 'data:text/markdown;base64,aGVsbG8=') }
    })
  })

  afterEach(() => {
    cleanup()
    $composerAttachments.set([])
    $connection.set(null)
    clearNotifications()
    setSessions(() => [])
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.restoreAllMocks()
  })

  async function mount(
    requestGateway: ReturnType<typeof vi.fn>,
    activeSessionIdRef?: MutableRefObject<string | null>,
    selectedStoredSessionIdRef?: MutableRefObject<string | null>
  ) {
    let handle: HarnessHandle | null = null
    await actRender(
      <Harness activeSessionIdRef={activeSessionIdRef} onReady={h => (handle = h)} refreshSessions={async () => undefined}
        requestGateway={requestGateway as never} selectedStoredSessionIdRef={selectedStoredSessionIdRef} />
    )
    await waitFor(() => expect(handle).not.toBeNull())
  }

  it('attaches the file once the socket is back instead of flagging the chip', async () => {
    let attaches = 0
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1

      if (attaches === 1) { throw new Error(GATEWAY_NOT_CONNECTED_MESSAGE) }

      return ATTACHED as never
    })

    await mount(requestGateway)
    $composerAttachments.set([FILE])

    await waitFor(() => expect($composerAttachments.get()[0]?.refText).toBe(ATTACHED.ref_text), { timeout: 4000 })
    expect(attaches).toBe(2)
    expect($composerAttachments.get()[0]?.uploadState).toBeUndefined()
    expect($notifications.get()).toEqual([])
  })

  it('still flags the chip at once for a failure that is not a dropped socket', async () => {
    let attaches = 0
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1
      throw new Error('attachment refused: not allowed for this session')
    })

    await mount(requestGateway)
    $composerAttachments.set([FILE])

    await waitFor(() => expect($composerAttachments.get()[0]?.uploadState).toBe('error'), { timeout: 4000 })
    expect(attaches).toBe(1)
    expect($notifications.get()).toHaveLength(1)
  })

  it('does not bring back a chip the user removed while the socket was down', async () => {
    let attaches = 0
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1
      throw new Error(GATEWAY_NOT_CONNECTED_MESSAGE)
    })

    await mount(requestGateway)
    $composerAttachments.set([FILE])
    await waitFor(() => expect(attaches).toBe(1))
    $composerAttachments.set([])

    await new Promise(resolve => setTimeout(resolve, 900))
    expect(attaches).toBe(1)
    expect($composerAttachments.get()).toEqual([])
    expect($notifications.get()).toEqual([])
  })

  it('gives up after its last wait and flags the chip, as a refused attach does', async () => {
    let attaches = 0
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1
      throw new Error(GATEWAY_NOT_CONNECTED_MESSAGE)
    })

    await mount(requestGateway)
    $composerAttachments.set([FILE])

    await waitFor(() => expect($composerAttachments.get()[0]?.uploadState).toBe('error'), { timeout: 9000 })
    expect(attaches).toBe(5)
    expect($notifications.get()).toHaveLength(1)
  }, 12_000)

  it('stops when the chat is left and frees the stashed chip so it attaches on return', async () => {
    const activeSessionIdRef: MutableRefObject<string | null> = { current: RUNTIME_SESSION_ID }
    const storedRef: MutableRefObject<string | null> = { current: 'stored-chat-a' }
    let attaches = 0
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1
      throw new Error(GATEWAY_NOT_CONNECTED_MESSAGE)
    })

    await mount(requestGateway, activeSessionIdRef, storedRef)
    $composerAttachments.set([FILE])
    await waitFor(() => expect($composerAttachments.get()[0]?.uploadState).toBe('uploading'))
    await waitFor(() => expect(attaches).toBe(1))

    // The user opens another chat: this chat's chip is stashed with its draft, still marked uploading.
    stashSessionDraft('stored-chat-a', '', $composerAttachments.get())
    $composerAttachments.set([])
    activeSessionIdRef.current = 'runtime-chat-b'
    storedRef.current = 'stored-chat-b'

    await new Promise(resolve => setTimeout(resolve, 900))
    expect(attaches).toBe(1)
    expect($composerAttachments.get()).toEqual([])
    expect(takeSessionDraft('stored-chat-a').attachments[0]?.uploadState).toBeUndefined()
    expect($notifications.get()).toEqual([])
    stashSessionDraft('stored-chat-a', '', [])
  })

  it('leaves the other chat alone when a resend started here fails after the user left', async () => {
    const activeSessionIdRef: MutableRefObject<string | null> = { current: RUNTIME_SESSION_ID }
    const storedRef: MutableRefObject<string | null> = { current: 'stored-chat-a' }
    let attaches = 0
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1

      // The second attempt is sent while this chat is still in front, and is refused after the switch.
      if (attaches === 2) {
        stashSessionDraft('stored-chat-a', '', $composerAttachments.get())
        // Chat B holds the same file, uploading on its own.
        $composerAttachments.set([{ ...FILE, uploadState: 'uploading' as const }])
        activeSessionIdRef.current = 'runtime-chat-b'
        storedRef.current = 'stored-chat-b'
        throw new Error('attachment refused: not allowed for this session')
      }

      throw new Error(GATEWAY_NOT_CONNECTED_MESSAGE)
    })

    await mount(requestGateway, activeSessionIdRef, storedRef)
    $composerAttachments.set([FILE])
    await waitFor(() => expect(attaches).toBe(2), { timeout: 3000 })

    await new Promise(resolve => setTimeout(resolve, 200))
    expect($composerAttachments.get()[0]?.uploadState).toBe('uploading')
    expect($notifications.get()).toEqual([])
    expect(takeSessionDraft('stored-chat-a').attachments[0]?.uploadState).toBeUndefined()
    stashSessionDraft('stored-chat-a', '', [])
  })

  it('does not put a late result on a chip that was removed and dropped again', async () => {
    let attaches = 0
    let finishSecond: () => void = () => {}
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1

      if (attaches === 1) { throw new Error(GATEWAY_NOT_CONNECTED_MESSAGE) }

      await new Promise<void>(resolve => { finishSecond = resolve })

      return ATTACHED as never
    })

    await mount(requestGateway)
    $composerAttachments.set([FILE])
    await waitFor(() => expect(attaches).toBe(2), { timeout: 3000 })

    // While the resend is in flight the user removes the chip and drops the same file again.
    $composerAttachments.set([])
    $composerAttachments.set([{ ...FILE }])
    finishSecond()

    await new Promise(resolve => setTimeout(resolve, 200))
    expect($composerAttachments.get()).toHaveLength(1)
    expect($composerAttachments.get()[0]?.refText).toBeUndefined()
    expect($notifications.get()).toEqual([])
  })

  it('does not put a late failure on a chip that was removed and dropped again', async () => {
    let attaches = 0
    let failSecond: () => void = () => {}
    const requestGateway = vi.fn(async (method: string) => {
      if (method !== 'file.attach') { return {} as never }
      attaches += 1

      if (attaches === 1) { throw new Error(GATEWAY_NOT_CONNECTED_MESSAGE) }

      await new Promise<void>(resolve => { failSecond = resolve })
      throw new Error('attachment refused: not allowed for this session')
    })

    await mount(requestGateway)
    $composerAttachments.set([FILE])
    await waitFor(() => expect(attaches).toBe(2), { timeout: 3000 })

    $composerAttachments.set([])
    $composerAttachments.set([{ ...FILE }])
    failSecond()

    await new Promise(resolve => setTimeout(resolve, 200))
    expect($composerAttachments.get()).toHaveLength(1)
    expect($composerAttachments.get()[0]?.uploadState).toBeUndefined()
    expect($notifications.get()).toEqual([])
  })
})
